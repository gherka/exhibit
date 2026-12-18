'''
Mini module for generating the weights table & related outputs
'''

# Standard library imports
from collections import namedtuple

# External library imports
import pandas as pd
import numpy as np

# Exhibit import
from ..constants import MISSING_DATA_STR
from ..utils import has_inline_values, is_paired
from ..sql import query_exhibit_database

# EXPORTABLE METHODS
# ==================
def generate_weights_table(spec_dict, target_cols):
    '''
    Lookup table for weights

    Parameters
    ----------
    spec_dict : dict
        original user spec
    target_cols:
        a subset of columns meant for the weights_table

    Returns
    -------
    dictionary where index levels are keys and
    the weight column is the lookup value (as namedtuple)

    Weights and probabilities should be at least 0.001;
    even if the original, non-anonymised data has a smaller
    probability.
    '''

    tuple_list = []

    #second element in the tuple is the column's equal weight
    #in case we're fitting a distribution
    Weights = namedtuple("Weights", ["weight", "equal_weight"])

    num_cols = (
        set(spec_dict["metadata"]["numerical_columns"]) -
        set(spec_dict["derived_columns"])
    )

    for cat_col in target_cols:

        # paired columns don't need weights as they follow their parent's
        if is_paired(spec_dict, cat_col):
            continue

        col_attrs = spec_dict["columns"][cat_col]
        val_count = col_attrs["uniques"]
        # an all-null column can't tell one row apart from another
        is_empty = not val_count or col_attrs.get("miss_probability") == 1
        equal_weight = 1 if is_empty else 1 / val_count
        full_anon_flag = False

        #if column is put into exhibit DB or uses a DB set, weights are always uniform
        if not has_inline_values(spec_dict, cat_col):

            full_anon_flag = True
            ws_df = _generate_weights_dataframe_from_sql(cat_col, spec_dict, num_cols)

        else:
            #meaning, there are original_values, including weights
            ws_df = spec_dict["columns"][cat_col]["original_values"]

        #get weights and values, from whatever WS was created
        for num_col in num_cols:

            #if numerical column is missing from original_values DF (can happen when
            #spec is generated outside of CLI / manually), use equal_weights.
            if num_col not in ws_df.columns: #pragma: no cover
                ws_df[num_col] = equal_weight

            ws = ws_df[num_col].astype(float)
            # because we might've taken the FULL anon_set (150 or more),
            # we need to make sure the weights are correct!
            if is_empty:
                # a weight of 1 means an all-null column leaves numbers unaffected
                ws[:] = 1.0
            elif not full_anon_flag:
                ws /= ws.sum()
            ws_vals = ws_df[cat_col]

            for val, weight in zip(ws_vals, ws):

                tuple_list.append(
                    (num_col, cat_col, val, Weights(weight, equal_weight))
                )

    #collect everything into output_df
    output_df = pd.DataFrame(tuple_list,
                             columns=["num_col", "cat_col", "cat_value", "weights"])

    #move the indexed dataframe to dict for perfomance
    result = (
        output_df
            .set_index(["num_col", "cat_col", "cat_value"])
            .to_dict(orient="index")
    )

    return result

def generate_weights(df, cat_col, num_col, ew=False):
    '''
    Weights are generated for each value in a categorical column, where 1 means
    100% of the numerical column is allocated to that value.

    Parameters
    ----------
    df : pd.DataFrame
        source dataframe
    cat_col : str
        categorical column
    num_col : str
        numerical column
    ew : Boolean
        equal_weights parameter from CLI; equalises only real categories.
        MISSING keeps its observed share.

    Returns
    -------
    List of weights in ascending order of category values, with the
    MISSING_DATA_STR entry last if (and only if) cat_col has nulls. Weights are
    unrounded and unfloored and sum to 1 (or are all zero if the numerical column
    sums to zero). Any rounding / flooring for display belongs in the formatter.
    '''

    # since weights are used at a per-row basis, we need to take an average of the
    # numerical column per each categorical value to avoid over- and under-sized effects
    # of duplicate rows. All NAs in numerical columns are treated as zeroes.

    # True/False can't be sorted alongside (or, if nullable, hold) the
    # MISSING_DATA_STR placeholder
    if pd.api.types.infer_dtype(df[cat_col]) == "boolean":
        df = df.assign(**{cat_col: df[cat_col].astype("str")})

    # make sure we have MISSING_DATA_STR placeholder as a category

    if (
      isinstance(df[cat_col].dtype, pd.CategoricalDtype) and
      MISSING_DATA_STR not in df[cat_col].cat.categories):
        df[cat_col] = df[cat_col].cat.add_categories([MISSING_DATA_STR])

    weights = (
        df
        .fillna({cat_col: MISSING_DATA_STR})
        .groupby([cat_col], observed=True)[num_col].mean().fillna(0)
    )

    temp_output = weights.sort_index(kind="mergesort")

    # pop and reinsert missing data placeholder at the end of the list; do not add
    # a placeholder if source cat col doesn't have any missing data
    if MISSING_DATA_STR in temp_output.index:
        cached = temp_output[temp_output.index == MISSING_DATA_STR]
        temp_output = temp_output.drop(MISSING_DATA_STR)
        temp_output = pd.concat([temp_output, cached])

    # normalise so the weights sum to 1; an all-zero column stays all zero
    total = temp_output.sum()
    temp_output = temp_output / total if total else temp_output * 0

    # equalise real categories only; MISSING keeps its normalised share, so the
    # column still sums to 1
    if ew:
        real = (temp_output.index != MISSING_DATA_STR)
        if real.any():
            miss_weight = temp_output[~real].sum()
            temp_output[real] = (1 - miss_weight) / real.sum()

    return temp_output.to_list()

def target_columns_for_weights_table(spec_dict):
    '''
    Helper function to determine which columns should be used
    in the weights table.

    Time columns and paired columns are excluded because they
    don't in themselves contribute a different weight depending
    on their value (time values are equal and paired columns have
    the same weight as their parent columns).

    Parameters
    ----------
    spec_dict : dict
        original user specification

    Returns
    -------
    A set of column names
    '''

    fixed_sql_sets = ["random", "mountains", "birds", "patients"]

    cat_cols = spec_dict["metadata"]["categorical_columns"] # includes linked
    cat_cols_set = set(cat_cols)

    # drop columns, like(paired / regex columns) that we don't expect to have num. weights
    for cat_col in cat_cols:

        if is_paired(spec_dict, cat_col):
            cat_cols_set.remove(cat_col)
            continue

        anon_set = spec_dict["columns"][cat_col]["anonymising_set"]

        # if we're missing original_values, there can be no weights
        orig_vals = spec_dict["columns"][cat_col]["original_values"]
        if orig_vals is None or (isinstance(orig_vals, pd.DataFrame) and orig_vals.empty): #pragma: no cover
            cat_cols_set.remove(cat_col)
            continue

        # skip the checks for custom functions
        if callable(anon_set):
            continue
        if (
            is_paired(spec_dict, cat_col) or
            # we keep the columns if they are in fixed sets or have custom SQL;
            # because regex can be very variable, we assume that if anoymising set is not in
            # fixed sets, and doesn't start with SELECT, it's regex and shouldn't have weights
            (anon_set.split(".")[0] not in fixed_sql_sets and
            anon_set.strip().upper()[:6] != "SELECT")
            ):
            cat_cols_set.remove(cat_col)

    return cat_cols_set

# INNER MODULE METHODS
# ====================
def _generate_weights_dataframe_from_sql(cat_col, spec_dict, num_cols):
    '''
    Function to create a weights dataframe for a categorical column
    whose values are drawn from exhibit DB.

    There are 4 of possible scenarios:
     - random shuffle of existing values in a linked column
     - random shuffle of existing values in a standalone column
     - values drawn from an anonymising set for a linked column
     - values drawn from an anonymising set for a standaline column

    Anonymising set for a linked group is often given just by its name,
    like "mountains" which means we need to loop over ALL linked groups
    and ALL linked columns within them to find the exact right linked column.

    '''

    table_id = spec_dict["metadata"]["id"]
    linked_groups = spec_dict.get("linked_columns", [])
    anon_set = spec_dict["columns"][cat_col]["anonymising_set"]
    val_count = spec_dict["columns"][cat_col]["uniques"]

    #determine the source of the data (table_name and sql_column)
    if anon_set != "random":

        table_name, *sql_column = anon_set.split(".")

        #if column is part of linked group and set is multi-column
        #table_name will still be equal to anon_set, but sql_column
        #will have to depend on column's position in linked group
        if not sql_column:

            col_pos = None

            for linked_group in linked_groups:
                for i, col in enumerate(linked_group[1]):
                    if col == cat_col:
                        col_pos = i

            if col_pos is None:
                paired_cols = spec_dict["columns"][cat_col].get("paired_columns")
                if not paired_cols:
                    raise ValueError(
                        f"anonymising_set '{anon_set}' for {cat_col} names no column, "
                        f"which only works for linked or paired columns. Use "
                        f"'{anon_set}.<column>' instead.")
                # same rule as _generate_from_sql: match by name if the table has
                # the whole pair, otherwise the parent takes the first column
                columns = list(query_exhibit_database(table_name).columns)
                by_name = {cat_col, *paired_cols}.issubset(columns)
                col_pos = columns.index(cat_col) if by_name else 0

            ws_df = pd.DataFrame(
                data=(
                    query_exhibit_database(table_name)
                        .iloc[:, col_pos]
                        .drop_duplicates()
                )
            )

            #rename columns to match the source
            ws_df.columns = [cat_col]

        else:
            ws_df = pd.DataFrame(
                data=query_exhibit_database(table_name, sql_column)
            )
            #rename columns to match the source
            ws_df.columns = [cat_col]

    else:
        #two options:
        #either column is part if a linked group which means
        #the table_name is for the linked group, not column
        #or column is saved into db under its own name

        for linked_group in linked_groups:

            # skip the zero-th linked group reserved for user defined linkage
            if linked_group[0] == 0:
                continue

            if cat_col in linked_group[1]:

                table_name = f"temp_{table_id}_{linked_group[0]}"
                sql_column = cat_col.replace(" ", "$")

                ws_df = pd.DataFrame(
                    data=query_exhibit_database(table_name, sql_column)
                )
                break

        else:

            table_name = f"temp_{table_id}_{cat_col.replace(' ', '$')}"
            ws_df = pd.DataFrame(
                data=query_exhibit_database(table_name)
            )

    #Finally, generate equal weights for the column and put into weights_df
    for num_col in num_cols:
        ws_df[num_col] = 1 / val_count

    return ws_df

def _weights_transform(x, weights):
    '''
    Transform weights values, including zeroes and NaNs, to
    be betweeen 0.001 and 1.

    Vectorise this function!
    '''

    if x == 0:
        return 0

    if np.isnan(x): # pragma: no cover
        return np.nan

    return max(0.001, round(x / weights.sum(), 3))
