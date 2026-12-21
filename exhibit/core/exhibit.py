'''
-------------------------------------------------
Main Exhibit class
-------------------------------------------------
'''

# Standard library imports
import sys
from pathlib import Path

# External library imports
import dill
import numpy as np
import pandas as pd
# Exhiit imports
from .constants import MISSING_DATA_STR
from .constraints import ConstraintHandler
from .formatters import format_df_for_export
from .spec import ExhibitSpec
from .sql import query_exhibit_database
from .utils import (
    count_core_rows,
    get_attr_values,
    package_dir,
    read_with_date_parser,
)
from .validator import newValidator, SpecValidationError

from .generate.categorical import CategoricalDataGenerator
from .generate.continuous import generate_continuous_column
from .generate.derived import generate_derived_column
from .generate.geo import generate_geospatial_column
from .generate.missing import MissingDataGenerator
from .generate.uuids import generate_uuid_column
from .generate.weights import (
    generate_weights_table,
    target_columns_for_weights_table,
)

class Exhibit:
    '''
    The main class encapsulating the demonstrator

    Parameters
    ----------
    command        : str
        Either "fromdata" or "fromspec". Required.
    source         : str | pathlib.Path | pd.DataFrame
        Path to a .csv file ("fromdata") or a .yml file ("fromspec"). "fromdata"
        also accepts a Pandas DataFrame directly. Required.
    output         : str, optional
        Filename of the final output. If omitted, it's derived from the source
        filename with a _SPEC.yml or _DEMO.csv suffix, so it's required when the
        source is a DataFrame. When calling generate(), two special values return
        an object instead of writing a file: "specification" with "fromdata"
        returns the ExhibitSpec, so that you can modify it before writing it out,
        and "dataframe" with "fromspec" returns the demonstrator DataFrame.
    inline_limit   : int, optional
        Categorical columns with more unique values than this are saved in the
        exhibit database and not listed in the .yml specification for manual
        editing. Their values are equally likely unless the column is listed in
        save_probabilities. Default is 30. Only used with "fromdata".
    equal_weights  : bool, optional
        Use equal weights and probabilities for all categorical values, except that
        columns listed in save_probabilities which exceed the inline_limit keep
        their observed probabilities. Missing data keeps its observed proportion.
        Default is False. Only used with "fromdata".
    skip_columns   : set, optional
        Columns to skip when reading a .csv file; ignored if the source is a
        DataFrame. Only used with "fromdata".
    linked_columns : list, optional
        At least two columns linked with non-hierarchical relationships. Order is
        preserved because you might want to selectively disassociate neighbouring
        columns. Only used with "fromdata".
    uuid_columns   : set, optional
        Columns to treat as record identifiers. Only used with "fromdata".
    discrete_columns : set, optional
        Numerical columns to treat as categorical when reading a .csv file;
        ignored if the source is a DataFrame. Only used with "fromdata".
    save_probabilities : str | list | set, optional
        Categorical columns exceeding the inline_limit whose observed probabilities
        should be kept. A single column name can be passed as a string. For paired
        columns, naming a child column applies to its parent. Only used with
        "fromdata".
    derived_columns_first : bool, optional
        Generate derived columns before applying constraints, so that constraints
        can refer to them. Default is False. Only used with "fromspec".
    verbose        : bool, optional
        Show longer tracebacks for errors. Default is False.


    Internal attributes
    -------------------
    spec      : ExhibitSpec
        specification object built from the data or read from the .yml file
    spec_dict : dict
        dictionary form of the specification, used for data generation
    df        : pd.DataFrame
        source dataframe
    anon_df   : pd.DataFrame
        generated anonymised dataframe which serves as the final
        output when the class is used with "fromspec" command
    '''

    def __init__(
        self, command, source, output=None,
        inline_limit=30, equal_weights=False,
        skip_columns=None, linked_columns=None,
        uuid_columns=None, discrete_columns=None,
        save_probabilities=None, derived_columns_first=False,
        verbose=False):
        '''
        Initialise either from the CLI or by instantiating directly
        '''

        # Basic error checking on the arguments
        if linked_columns is not None and len(linked_columns) < 2:
            raise RuntimeError("Please provide at least two linked columns")

        # the command line converts paths already, but direct callers can pass a str
        if isinstance(source, str):
            source = Path(source)

        self.command = command
        self.source = source
        self.output = output
        self.inline_limit = inline_limit
        self.equal_weights = equal_weights
        self.skip_columns = skip_columns or set()
        self.linked_columns= linked_columns or []
        self.uuid_columns= uuid_columns or set()
        self.discrete_columns = discrete_columns or set()
        self.save_probabilities = save_probabilities or set()
        self.derived_columns_first = derived_columns_first
        self.verbose = verbose

        self.spec = None
        self.spec_dict = None
        self.df = None
        self.anon_df = None

        #Default verbosity is set in the boostrap.py to 0
        if self.verbose:
            sys.tracebacklimit = 1000

    def read_data(self):
        '''
        Attempt to read the .csv from source path.

        Alternatively, try to read the source as a dataframe directly.
        '''

        if isinstance(self.source, pd.DataFrame):
            self.df = self.source
        else:
            self.df = read_with_date_parser(
                path=self.source,
                skip_columns=self.skip_columns,
                discrete_columns=self.discrete_columns,
                )

        return self

    def generate_spec(self):
        '''
        Generating a spec requires a dataframe so this function should
        only be run after read_data()
        '''

        if self.df is not None:

            new_spec = ExhibitSpec.from_data(
                data=self.df,
                inline_limit=self.inline_limit,
                ew=self.equal_weights,
                user_linked_cols=self.linked_columns,
                uuid_cols=self.uuid_columns,
                save_probabilities=self.save_probabilities

            )

            self.spec      = new_spec
            self.spec_dict = new_spec.to_dict()

        return self

    def write_spec(self, spec_yaml=None):
        '''
        Write the YAML string generated from the spec_dict attribute
        to filepath specified in command line.
        '''

        if spec_yaml is None:
            spec_yaml = self.spec.to_yaml()

        if self.output is None:
            output_path = self.source.stem + "_SPEC" + ".yml"
        else:
            output_path = self.output

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(spec_yaml)

        print("Exhibit ready to view")

    def read_spec(self):
        '''
        Read the YAML file and save it as class attribute spec_dict

        Categorical columns have an "original_values" attribute set
        to be a string that can either contain original column values
        formatted in a csv-like table or a plain string indicating
        how the original values were processed (either as Paired columns
        or stored away in a temporary table in the exhibit database).

        If original values are a csv-like table, parse it early
        so that we can amend the dataframe in-place when using
        anonymised values from exhibit db in the generation process.
        '''

        # for internal testing, you can pass a spec_dict directly as spec rather than
        # having to create a .yml first in a temp directory and read it.
        if isinstance(self.source, dict): #pragma: no cover
            self.spec_dict = self.source
        else:
            self.spec = ExhibitSpec.from_yaml(self.source)
            self.spec_dict = self.spec.to_dict()

        return self

    def validate_spec(self):
        '''
        Users can (and are encouraged to) alter the spec to suit their requirements
        which can potentially lead to unexpected formatting and parsing errors.

        To avoid this, the newValidator class contains methods that check the
        integrity of the specification.

        If validation passes, update the specification with the validated one and
        return True, else return False with earlier helpful messages from validator.
        '''

        validated_spec = newValidator(self.spec_dict).run_validator()
        self.spec_dict = validated_spec
        return validated_spec is not None

    #pylint: disable=R0912, R0915
    def execute_spec(self):
        '''
        Function only runs if validate_spec returned True
        '''

        #0) INITIALIZE THE RANDOM GENERATOR
        seed=self.spec_dict["metadata"]["random_seed"]
        self.spec_dict["_rng"] = np.random.default_rng(seed=seed)

        #1) FIND THE NUMBER OF "CORE" ROWS TO GENERATE
        core_rows = count_core_rows(self.spec_dict)

        #2) GENERATE UUID COLUMNS
        # initialise an empty df
        anon_df = pd.DataFrame()
        for uuid_col_name in self.spec_dict["metadata"]["uuid_columns"] or set():

            dist = self.spec_dict["columns"][uuid_col_name]["frequency_distribution"]
            # optionally take the uuid_seed rather than spec-wide random seed
            uuid_seed = self.spec_dict["columns"][uuid_col_name].get(
                "uuid_seed", self.spec_dict["metadata"]["random_seed"])

            uuid_col = generate_uuid_column(
                uuid_col_name,
                self.spec_dict["metadata"]["number_of_rows"],
                self.spec_dict["columns"][uuid_col_name]["miss_probability"],
                dist,
                uuid_seed,
                self.spec_dict["columns"][uuid_col_name]["anonymising_set"]
            ).astype("category")

            anon_df.insert(0, uuid_col_name, uuid_col)

        #3) GENERATE CATEGORICAL PART OF THE DATASET (INC. TIMESERIES)
        # we pass anon_df in case anonymising_set SQL needs to reference existing UUIDs
        cat_gen = CategoricalDataGenerator(self.spec_dict, core_rows, anon_df)
        cat_df = cat_gen.generate()
        anon_df = pd.concat([anon_df, cat_df], axis=1)
        for cat_col in self.spec_dict["metadata"]["categorical_columns"]:
            anon_df[cat_col] = anon_df[cat_col].astype("category")
            if MISSING_DATA_STR not in anon_df[cat_col].cat.categories:
                anon_df[cat_col] = anon_df[cat_col].cat.add_categories(MISSING_DATA_STR)

        #4) ADD CONTINUOUS VARIABLES TO ANON DF
        # at this point, we don't have any Missing data placeholders (or actual nans)
        # these are added after this step when we can properly account for conditional
        # constraints and other inter-dependencies
        target_cols = target_columns_for_weights_table(self.spec_dict)
        wt = generate_weights_table(self.spec_dict, target_cols)

        # save the objects so that they are generated only once
        self.spec_dict["weights_table"] = wt
        self.spec_dict["weights_table_target_cols"] = target_cols

        for num_col in self.spec_dict["metadata"]["numerical_columns"]:

            # skip derived columns; they need main columns (inc. nulls) generated first
            if num_col in (self.spec_dict.get("derived_columns", {}) or {}):
                continue

            anon_df[num_col] = generate_continuous_column(
                                                    spec_dict=self.spec_dict,
                                                    anon_df=anon_df,
                                                    col_name=num_col
            )

        #5) GENERATE GEOSPATIAL COLUMNS
        geospatial_cols = [c for c, _ in get_attr_values(
        self.spec_dict, "type", col_names=True, types=["geospatial"])]
        num_rows = self.spec_dict["metadata"]["number_of_rows"]
        rng = self.spec_dict["_rng"]

        for col in geospatial_cols:

            # check if the column is the target of one of the "geo" custom actions
            # to avoid generating the data twice
            geo_action_targets = []
            custom_constraints = self.spec_dict["constraints"].get(
                "custom_constraints", None)

            if custom_constraints:
                for cc in custom_constraints.values():
                    cc_targets = cc["targets"]
                    for target_str, target_action in cc_targets.items():
                        if target_action[:3] == "geo":
                            geo_action_targets.extend(
                                [x.strip() for x in target_str.split(",")]
                            )

            if col in geo_action_targets:
                # add float placeholders to avoid errors when generating missing data
                geo_cols = [f"{col}_latitude", f"{col}_longitude"]
                # use 0.0 to ensure column dtype is float so that we could null them later
                anon_df[geo_cols] = 0.0
                continue

            h3_table_name = self.spec_dict["columns"][col]["h3_table"]
            dist = self.spec_dict["columns"][col]["distribution"]
            h3_ids = (
                query_exhibit_database(table_name=h3_table_name, column="h3", order="h3")
                .values.ravel())

            # pick the hex weights from the DB table, if any
            if dist== "uniform":
                h3_probs = None
            else:
                prob_col = query_exhibit_database(
                    table_name=h3_table_name, column=dist, order="h3", distinct=False)
                h3_probs = (prob_col / prob_col.sum()).values.ravel()

            geo_df = generate_geospatial_column(col, h3_ids, h3_probs, num_rows, rng)
            # due to rounding, the number of rows in anon_df can be smaller than
            # the number_of_rows specified in the metadata
            anon_df = pd.concat([anon_df, geo_df.iloc[:anon_df.shape[0], :]], axis=1)

        # Missing data can only be added after all categorical columns
        # and all continous columns have been generated. This is because
        # a categorical column might have a conditional constraint depending
        # on a continous column or vice versa. So initial values are generated
        # without regard for weights for Missing data which are later adjusted
        # as required.

        #6) GENERATE MISSING DATA IN ALL COLUMNS
        miss_gen = MissingDataGenerator(self.spec_dict, anon_df)
        anon_df = miss_gen.add_missing_data()

        #6.1) GENERATE DERIVED COLUMNS IF ANY ARE SPECIFIED
        if self.derived_columns_first: #pragma: no cover
            for name, calc in self.spec_dict["derived_columns"].items():
                if "Example" not in name:
                    anon_df[name] = generate_derived_column(anon_df, calc)

        #7) PROCESS BASIC AND CUSTOM CONSTRAINTS (IF ANY)
        # note that the ConstraintHandler changes the dtype of categorical columns from
        # Categorical to object to reduce dtype-related bugs / unexpected behaviour, like
        # when users supply a filter expression or want to add a new value to a column.
        ch = ConstraintHandler(self.spec_dict, anon_df)
        anon_df = ch.process_constraints()
        # if there are any constraints that affect categorical columns, we need to
        # re-run the generation of numerical columns because the constraints will
        # rearrange (sort, make distinct or same) the categorical values leaving
        # the original numerical values that don't correspond to correct weights
        constraint_targets = []
        cat_cols = self.spec_dict["metadata"]["categorical_columns"]
        cat_cols_set = set(cat_cols)

        if (ccs:=self.spec_dict["constraints"]["custom_constraints"]):

            for cc in ccs.values():
                for targets_string in cc["targets"]:
                    constraint_targets.extend(
                        [x.strip() for x in targets_string.split(",")])

        # check if there are common columns between constraint targets and cat_cols
        if cat_cols_set & set(constraint_targets):

            # fill NAs with a placeholder - so that correct weights could be used
            anon_df.loc[:, cat_cols] = (
                anon_df.loc[:, cat_cols].fillna(MISSING_DATA_STR))

            # we don't want to re-create continuous columns that were subject of a cc
            num_cols = (
                set(self.spec_dict["metadata"]["numerical_columns"]) -
                set(constraint_targets)
            )
            for num_col in num_cols:

                # derived columns won't have weight so typically we ignore them, however
                # at the end of this stage, we need to revisit those derived columns that
                # reference re-generated columns in their definition because that might
                # have changed from when the derived columns have been originally created
                if num_col in self.spec_dict["derived_columns"]: # pragma: no cover
                    continue

                # now, we'll regenerated continuous columns (in case constraints altered
                # the row weights), but we don't want to erase all the missing values so
                # only do it for the masked portion of anon_df that DOESN'T have NA.
                num_col_na_mask = anon_df[num_col].isna()
                anon_df.loc[~num_col_na_mask, num_col] = generate_continuous_column(
                    spec_dict=self.spec_dict,
                    anon_df=anon_df.loc[~num_col_na_mask],
                    col_name=num_col
                )
            # see comments above as to why we're re-generating derived columns
            derived = self.spec_dict["derived_columns"].items()
            for derived_col, derived_def in derived: #pragma: no cover
                for num_col in num_cols:
                    if num_col in derived_def:
                        anon_df[derived_col] = generate_derived_column(anon_df, derived_def)
                        break
            # change the missing data placeholder back to NAs
            anon_df.loc[:, cat_cols] = anon_df.loc[:, cat_cols].map(
            lambda x: np.nan if x == MISSING_DATA_STR else x)

        #8) GENERATE DERIVED COLUMNS IF ANY ARE SPECIFIED
        if not self.derived_columns_first:
            for name, calc in self.spec_dict["derived_columns"].items():
                if "Example" not in name:
                    anon_df[name] = generate_derived_column(anon_df, calc)

        #9) CHECK IF DUPLICATES ARE OK
        # only consider categorical, date and uuid columns for potential duplicates;
        # numerical, derived and geospatial (lat / long) columns are left out
        if not self.spec_dict["constraints"]["allow_duplicates"]:

            metadata = self.spec_dict["metadata"]
            dup_candidates = set()
            for key in ("categorical_columns", "date_columns", "uuid_columns"):
                dup_candidates.update(metadata.get(key) or [])

            dup_cols = [x for x in anon_df.columns if x in dup_candidates]

            # nothing to compare if there are no such columns
            if dup_cols:
                duplicated_idx = anon_df.duplicated(subset=dup_cols)
                number_dropped = sum(duplicated_idx)
                if number_dropped > 0:
                    print(f"WARNING: Deleted {number_dropped} duplicates.")
                    anon_df = anon_df.loc[~duplicated_idx, :].reset_index(drop=True)

        #10) APPLY ML MODELS; EXPERIMENTAL; NOT TESTED BY CI TO AVOID ADDING ML
        # DEPENDENCIES TO THE BUILD
        if models := self.spec_dict.get("models", None): #pragma: no cover

            for model_name, params in models.items():
                # load the model object
                with open(package_dir("models", f"{model_name}.pickle"), "rb") as f:
                    model = dill.load(f)

                # apply the model to the anon_df
                anon_df = model.apply_model(anon_df, **params)

        #11) SAVE THE GENERATED DATASET AS CLASS ATTRIBUTE FOR EXPORT
        self.anon_df = anon_df

    def write_data(self): # pragma: no cover
        '''
        Save the generated anonymised dataset to .csv
        '''

        if self.output is None:
            output_path = self.source.stem + "_DEMO" + ".csv"
        else:
            output_path = self.output

        # run formatting checks, like converting timestamp deltas to clean strings
        self.anon_df = format_df_for_export(self.anon_df)
        self.anon_df.to_csv(output_path, index=False)

        print("Exhibit ready to view")

    def generate(self):
        '''
        Public method for generating either the data or the specification
        depending on how the Exhibit class was instantiated.
        '''

        if self.command == "fromdata":
            self.read_data()
            self.generate_spec()

            # special case for when user wants to edit demo spec before saving it
            if self.output == "specification": #pragma: no cover
                return self.spec

            self.write_spec()
            return None

        if self.command == "fromspec":
            self.read_spec()

            if not self.validate_spec():

                raise SpecValidationError(
                    "The specification failed validation. See the messages above "
                    "for details, fix the listed problems and try again.")

            self.execute_spec()

            # special case for when user wants to edit demo data before saving it
            if self.output == "dataframe": #pragma: no cover
                return self.anon_df

            self.write_data()
            return None

        raise RuntimeError( #pragma: no cover
            "Generation command not recognized. Please initialise Exhibit "
            "with a valid command.")
