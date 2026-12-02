'''
-------------------------------------------------
This module contains tests that are run
before a new spec is sent to the execution
-------------------------------------------------
'''

# Standard library imports
from operator import mul
from functools import reduce
from itertools import chain
import textwrap

# Exhibit imports
from .constants import ORIGINAL_VALUES_PAIRED
from .constraints import tokenise_basic_constraint
from .utils import get_attr_values, is_paired
from .sql import get_number_of_table_rows, get_number_of_table_columns

class SpecValidationError(RuntimeError):
    '''
    Raised when the specification fails validation.
    '''

class newValidator:
    '''
    Add any methods used to validate the spec prior to
    executing it to this class.

    All methods that start with "validate" will be run
    before the spec is handed over to data generation routine
    '''

    def __init__(self, spec_dict):
        '''
        Save the specification dictionary and the category threshold
        as class attributes for re-use by validation methods.
        '''

        self.spec_dict = spec_dict
        self.inline_limit = self.spec_dict["metadata"]["inline_limit"]
        self.fixed_sql_sets = ["mountains", "birds", "patients"]

    def run_validator(self):
        '''
        Run all validator methods defined in the class

        Each validator methods returns True or False and might
        change the original spec so return either the validated spec
        or None, meaning the validation failed.
        '''

        gen = (m for m in dir(self) if "validate" in m)

        for method in gen:
            if not getattr(self, method)():
                return None
        return self.spec_dict

    def validate_column_names(self, spec_dict=None):
        '''
        Make sure there are no identically-named columns
        between the main and derived sections.
        '''

        if spec_dict is None:
            spec_dict = self.spec_dict

        fail_msg = textwrap.dedent("""
        VALIDATION FAIL: Duplicated column names %(dupes)s. Please rename.
        """)

        dupes = (
            set(spec_dict["columns"]) &
            set(spec_dict["derived_columns"])
        )

        if dupes:
            print(fail_msg % {"dupes" : dupes})
            return False

        return True

    def validate_number_of_rows(self, spec_dict=None):
        '''
        The number of rows requested by the user can't
        be fewer than the multiplication of numbers of
        unique values in columns set to NOT have any
        missing.
        '''

        if spec_dict is None:
            spec_dict = self.spec_dict

        cross_join = get_attr_values(
            spec_dict, "cross_join_all_unique_values", include_paired=False)
        uniques = get_attr_values(spec_dict, "uniques", include_paired=False)

        nums = [1]

        for xjoin_flag, value in zip(cross_join, uniques):
            if (xjoin_flag is True) & (value is not None):
                nums.append(value)

        min_combi = reduce(mul, nums)

        fail_msg = textwrap.dedent(f"""
        VALIDATION FAIL: Requested number of rows is below the
        minimum possible combintations({min_combi})
        """)

        if spec_dict["metadata"]["number_of_rows"] < min_combi:
            print(fail_msg)
            return False
        return True

    def validate_linked_cols(self, spec_dict=None):
        '''
        All linked columns should share certain attributes
        To future proof the checking of anonymising sets, add
        a check to see if linked columns are specified using
        mixed notation: mountains for one column and mountains.peak
        for another.
        '''

        if spec_dict is None:
            spec_dict = self.spec_dict

        LINKED_ATTRS = ["anonymising_set"]

        fail_msg = textwrap.dedent("""
        VALIDATION FAIL: linked columns must have matching attributes (%(err_attr)s)
        """)

        for linked_col_group in spec_dict["linked_columns"] or []:
            #linked_columns[0] is the index of linked group; actual columns are [1]
            linked_cols = linked_col_group[1]

            for attr in LINKED_ATTRS:

                group_flags = set()

                for col in linked_cols:

                    if is_paired(spec_dict, col):
                        continue

                    group_flags.add(spec_dict["columns"][col][attr].split(".")[0])

                #each linked group should have 1 value for each attribute
                if len(group_flags) != 1:
                    print(fail_msg % {"err_attr" : attr})
                    return False

        return True

    def validate_paired_cols(self, spec_dict=None):
        '''
        Child columns follow their parent in all shared attributes (anonymising_set,
        cross_join_all_unique_values, etc.), so we only validate the structure,
        checking both directions of the relationship:

        - parent -> child: every name in a parent's paired_columns must be an
          existing child column that names this parent in its parent_column.
        - child -> parent: every child column must have a parent_column that names
          an existing, non-child categorical column which lists the child in its
          paired_columns.

        All problems are collected and reported together.
        '''

        if spec_dict is None:
            spec_dict = self.spec_dict

        columns = spec_dict["columns"]
        errors = []

        # parent -> child
        for parent, children in get_attr_values(
            spec_dict, "paired_columns", col_names=True, types=["categorical"]):

            for child in children or []:
                if child not in columns:
                    errors.append(
                        f"'{parent}' lists '{child}' in paired_columns, "
                        "but there is no such column.")
                elif not is_paired(spec_dict, child):
                    errors.append(
                        f"'{parent}' lists '{child}' in paired_columns, but "
                        f"'{child}' is not a child column (its original_values "
                        f"should be '{ORIGINAL_VALUES_PAIRED}').")
                elif columns[child].get("parent_column") != parent:
                    errors.append(
                        f"'{parent}' lists '{child}' in paired_columns, but "
                        f"'{child}' names '{columns[child].get('parent_column')}' "
                        "as its parent_column.")

        # child -> parent
        for child, attrs in columns.items():

            if attrs.get("type") != "categorical":
                continue

            looks_like_child = is_paired(spec_dict, child)

            if not looks_like_child and "parent_column" not in attrs:
                continue

            if not looks_like_child:
                errors.append(
                    f"'{child}' has a parent_column but its original_values "
                    f"is not '{ORIGINAL_VALUES_PAIRED}'.")
                continue

            parent = attrs.get("parent_column")

            if not isinstance(parent, str) or parent not in columns:
                errors.append(
                    f"Child column '{child}' has no valid parent_column "
                    f"(got {parent!r}); it must name an existing column.")
            elif columns[parent].get("type") != "categorical":
                errors.append(
                    f"The parent_column of '{child}' ('{parent}') must be "
                    "a categorical column.")
            elif is_paired(spec_dict, parent):
                errors.append(
                    f"The parent_column of '{child}' ('{parent}') is itself "
                    "a child column; a parent can't also be a child.")
            elif child not in (columns[parent].get("paired_columns") or []):
                errors.append(
                    f"'{child}' names '{parent}' as its parent_column, but "
                    f"'{parent}' doesn't list '{child}' in paired_columns.")

        if errors:
            print(textwrap.dedent("""
            VALIDATION FAIL: Parent / child (paired) columns are inconsistent:
            """) + "\n".join(f"  - {e}" for e in errors) + "\n")
            return False

        return True

    def validate_anonymising_set_length(self, spec_dict=None):
        '''
        Number of unique values of an anonymising set must be
        at least the same as the number of unique values of the
        column that is being anonymised
        '''

        if spec_dict is None:
            spec_dict = self.spec_dict

        fail_msg = textwrap.dedent("""
        VALIDATION FAIL: %(anon_set)s has fewer distinct values than column %(col)s
        """)

        for c, v in get_attr_values(
                spec_dict=spec_dict,
                attr="anonymising_set",
                col_names=True,
                types=["categorical"],
                include_paired=False):
            # ignore anonymising_sets that have custom functions
            if callable(v):
                return True

            if v.split(".")[0] in self.fixed_sql_sets:
                col_uniques = spec_dict["columns"][c]["uniques"]
                anon_uniques = get_number_of_table_rows(v)

                if col_uniques > anon_uniques:
                    print(fail_msg % {
                    "anon_set" : v,
                    "col" : c
                    })
                    return False

        return True

    def validate_anonymising_set_width(self, spec_dict=None):
        '''
        To anonymise linked columns with a non-random set, this set
        needs to have the same (or greater) number of columns as the
        linked columns group
        '''

        if spec_dict is None:
            spec_dict = self.spec_dict

        fail_msg = textwrap.dedent("""
        VALIDATION FAIL: %(anon_set)s has fewer columns than linked group %(col)s
        """)

        if spec_dict.get("linked_columns", None):

            for linked_group in spec_dict["linked_columns"]:
                linked_set = spec_dict["columns"][linked_group[1][0]]["anonymising_set"]
                linked_set = linked_set.split(".")[0]
                linked_col_count = len(linked_group[1])

                if linked_set != "random":
                    anon_col_count = get_number_of_table_columns(linked_set)
                    if linked_col_count > anon_col_count:
                        print(fail_msg % {
                        "anon_set" : linked_set,
                        "col" : ", ".join(linked_group[1])
                        })
                        return False
        return True

    def validate_basic_constraints(self, spec_dict=None):
        '''
        User can enter basic constraints linking two numerical columns
        or a single column and a scalar value, like Column A < 100.

        Each constraint must yield 3-element tuple: Column A, operator
        and the comparison value / column.
        '''

        if spec_dict is None:
            spec_dict = self.spec_dict

        fail_msg = textwrap.dedent("""
        VALIDATION FAIL: Tokenisation failed for %s
        """)

        if spec_dict["constraints"]["basic_constraints"]:

            for constraint in spec_dict["constraints"]["basic_constraints"]:

                # tokenise without cleaning up - as user has entered them
                tcon = tokenise_basic_constraint(constraint)

                # all constraints should dissembe into 3 parts
                # spaces must be enclosed by tilda
                # dependent column name (x) must exist in the dataset

                fail_conds = (
                    (len(tcon) != 3) |
                    ((" " in tcon.x) & ("~" not in tcon.x)) |
                    ((" " in tcon.y) & ("~" not in tcon.y)) |
                    (tcon.x.replace("~", "") in
                         spec_dict["metadata"]["categorical_columns"])
                )

                if fail_conds:
                    print(fail_msg % constraint)
                    return False
        return True

    def validate_distribution_parameters(self, spec_dict=None):
        '''
        User can specify how to generate numerical values - either
        from a uniform distribution with dispersion or from a normal
        distribution. Both options require certain parameters to function.
        '''

        if spec_dict is None:
            spec_dict = self.spec_dict

        # dispersion is optional and will default to zero

        dist_params = {
            "target_sum",
            "target_min",
            "target_max",
            "target_mean",
            "target_std",
        }

        fail_msg = textwrap.dedent("""
        VALIDATION FAIL: At least one distribution parameter is required for column %s
        """)

        for num_col in spec_dict["metadata"]["numerical_columns"]:

            col = spec_dict["columns"].get(num_col, None)
            #columns in derived section don't have any parameters
            if not col:
                continue

            #at least one dist parameter has to be present
            if dist_params.isdisjoint(col["distribution_parameters"].keys()):
                print(fail_msg % num_col)
                return False

        return True

    def validate_no_repeating_columns_in_linked_groups(self, spec_dict=None):
        '''
        Doc string
        '''

        if spec_dict is None:
            spec_dict = self.spec_dict

        fail_msg = textwrap.dedent("""
        VALIDATION FAIL: Duplicate column(s) in linked groups
        """)

        nested_list = spec_dict["linked_columns"] or []
        flat_list = list(chain(*[sublist for _, sublist in nested_list]))
        flat_set = set(flat_list)

        if len(flat_list) != len(flat_set):
            print(fail_msg)
            return False

        return True

    def validate_metadata_columns(self, spec_dict=None):
        '''
        All columns defined in the spec must be listed in the appropriate metadata
        section. When the spec is generated from data, this happens automatically.
        However, when creating a spec from scratch, duplicating column names in the spec
        and the metadata can get tedious and is prone to errors. This validator ensures
        that any columns added to the spec, will also be added to the metadata.
        '''

        if spec_dict is None:
            spec_dict = self.spec_dict

        warn_msg = textwrap.dedent("""
        VALIDATION WARNING: Metadata updated with missing columns
        """)

        warn = False

        m_uuid = spec_dict["metadata"].get("uuid_columns", [])
        m_cat = spec_dict["metadata"].get("categorical_columns", [])
        m_num = spec_dict["metadata"].get("numerical_columns", [])
        m_date = spec_dict["metadata"].get("date_columns", [])
        m_geo = spec_dict["metadata"].get("geospatial_columns", [])

        col_types = {
            "uuid" : m_uuid,
            "categorical" : m_cat,
            "continuous" : m_num,
            "date" : m_date,
            "geospatial" : m_geo
        }

        for col, col_attrs in spec_dict["columns"].items():
            col_type = col_attrs["type"]
            if col not in col_types[col_type]:
                col_types[col_type].append(col)
                warn = True

        if warn:
            print(warn_msg)

        return True
