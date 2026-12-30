'''
Module isolating methods and classes to find, process and generate
hierarchically (one to many) linked columns. For user-defined linked
columns where the relationships are coded in a lookup + matrix see
the matrix module.
'''

# Standard library imports
from itertools import combinations
from collections import deque, defaultdict
import warnings

# External library imports
import pandas as pd
import numpy as np

# Exhibit import
from ..utils import exceeds_inline_limit, has_inline_values, is_paired
from ..sql import query_exhibit_database, check_table_exists
from ..constants import MISSING_DATA_STR, ORIGINAL_VALUES_PAIRED

# EXPORTABLE METHODS & CLASSES
# ============================
class LinkedColumnsTree:
    '''
    Organizes a list of tuples into a matrix of sorts
    where each row is a list of columns ordered from
    ancestor to descendants.

    connection tuples should come in ancestor first.

    Think of a good test to make sure this class
    is working as intended.
    '''

    def __init__(self, connections):
        '''
        Main output of the class is stored in the tree attribute
        as a list of tuples of the form:
        (linked columns group number,
        list of grouped columns)

        chain counter starts from 1 because zero is reserved for user-defined
        linked columns; there is only ever going to be one group of them.
        '''

        self.chain_counter = 1
        self.chains = self.process_nodes(connections)
        self.tree = [(i, l) for i, l in self.chains.items()]

    def process_nodes(self, connections, chains=None):
        '''
        Recursively build chains from connections.

        Returns a dictionary with chain_id : chain
        '''

        #initialise empty chains dictionary
        if chains is None:
            chains = {1: []}

        #stop condition for recursion
        if not connections:
            return chains

        #create a new chain from the first pair of nodes
        chains = self.create_new_chain(connections[0], chains)

        #fill the chain with the rest of the nodes, if able
        finished_chain, remaining_connections = self.build_chain(
            connections, chains[self.chain_counter-1])

        chains[self.chain_counter-1] = finished_chain

        return self.process_nodes(remaining_connections, chains)

    def build_chain(self, connections, chain):
        '''
        Changes to the passed in chain are happening in-place
        because chain is a mutable list. Maybe refactor later.

        Returns remaining connection pairs in a list after the
        initial chain was finalized.
        '''

        #make a copy of connections to remove processed pairs
        inner_loop = list(connections)

        #if variable doesn't get overridden as part of the loop,
        #it means the chain is finished and nothing can be done
        #with any of the pairs as pertains to the worked-on chain.
        reset = False

        for connection in connections:
            #connection already exists
            if self.nodes_in_chain_already(connection, chain):
                inner_loop.remove(connection)
                reset = True
                continue
            #it's possible to extend one of the existing chains
            if self.can_extend_chain(connection, chain):
                chain = self.extend_chain(connection, chain)
                inner_loop.remove(connection)
                reset = True
                continue
            #it's possible to prepend one of the existing chains
            if self.can_prepend_chain(connection, chain):
                chain = self.prepend_chain(connection, chain)
                inner_loop.remove(connection)
                reset = True
                continue
            #is the connection one of two that can be merged and new node spliced-in
            if self.splice_node(connection, connections, chain, inner_loop):
                reset = True

        if reset:
            return self.build_chain(inner_loop, chain)

        return chain, inner_loop

    def create_new_chain(self, connection, chains):
        '''
        Each chain has to have at least two seeding nodes.

        This function uses chain_counter from the outer scope
        (defined in the __init__)

        Returns an updated chains dictionary
        '''

        opening_node, closing_node = connection

        chains[self.chain_counter] = [opening_node, closing_node]
        self.chain_counter += 1

        return chains

    def extend_chain(self, connection, chain):
        '''
        Append new_node to the end of an existing chain.
        '''

        return chain + [connection[1]]

    def prepend_chain(self, connection, chain):
        '''
        Extend the chain in other direction, adding new node to the front
        '''

        return [connection[0]] + chain

    def nodes_in_chain_already(self, connection, chain):
        '''
        Ensure we're not creating new chains from node pairs
        that are already included in other chains.
        '''

        return connection[0] in chain and connection[1] in chain

    def can_extend_chain(self, connection, chain):
        '''
        Convenience function
        '''

        return connection[0] == chain[-1]

    def can_prepend_chain(self, connection, chain):
        '''
        Convenience function
        '''

        return connection[1] == chain[0]

    def splice_node(self, connection, connections, chain, inner_loop):
        '''
        Connections are pairs of columns that are hierarchically
        linked so if multiple columns are linked in a single chain,
        we need to re-consititute the chain from these paired links.

        Also, the order of the pairs in connections is not guaranteed,
        so we need to iterate until we're certain no link is missed.

        It's also crucial that we only create un-interrupted chains so
        [B,C] is a valid link in the [A,B,C,D] chain if there are also
        [A,B] AND [C,D] links.
        '''

        #Example: initial chain = [A, D]
        for splice_buddy in connections:

            splice_node = None

            if connection[1] == splice_buddy[0]: # (A, B) + (B, D)
                opening_node = connection[0]
                closing_node = splice_buddy[1]
                splice_node = connection[1]

            elif connection[0] == splice_buddy[1]: # (B, D) + (A, B)
                opening_node = splice_buddy[0]
                closing_node = connection[1]
                splice_node = connection[0]

            if splice_node: # noqa

                if (
                    opening_node in chain and
                    closing_node in chain and
                    abs(chain.index(opening_node) - chain.index(closing_node)) == 1):
                    chain.insert(chain.index(opening_node) + 1, splice_node) #in-place
                    inner_loop.remove(connection)
                    return True

        return False

def generate_linked_anon_df(spec_dict, linked_group: tuple[int, list[str]], num_rows):
    '''
    Create a dataframe for a SINGLE linked group

    Parameters
    ----------
        spec_dict : dict
            YAML specification de-serialised into a dictionary
        linked_group : tuple
            tuple consisting of linked group number and a list of linked columns
        num_rows : number
            how many rows to generate

    Returns
    -------
    Linked dataframe
    '''

    gen = _LinkedDataGenerator(spec_dict, linked_group, num_rows)

    # make sure to scramble the order and drop index to avoid problems
    # with clustered values and sorting when pd.concat-ing
    linked_df = (
        gen.pick_scenario()
            .sample(frac=1, random_state=np.random.PCG64(0))
            .reset_index(drop=True)
    )

    return linked_df

def find_hierarchically_linked_columns(df, spec, user_linked_cols=None):
    '''
    Given a dataframe df, return a list
    of tuples with column names where values in
    the second column are always paired with the
    same value in the first column (many:1 relationship)
    '''

    linked = []

    #single value and paired columns are ignored
    cols = set()

    for col in spec["metadata"]["categorical_columns"]:

        original_values = spec["columns"][col]["original_values"]

        is_paired_child = (
            isinstance(original_values, str)
            and original_values == ORIGINAL_VALUES_PAIRED
        )

        cond = df[col].nunique() > 1 and not is_paired_child

        if cond:
            cols.add(col)

    # user defined linked columns take precedence over hierarchical
    if user_linked_cols is not None:
        cols = cols.difference(set(user_linked_cols))

    # since set is unordered, the linked tree can change from one run to another
    cols = sorted(cols)

    #combinations produce a pair only once (AB, not AB + BA)
    for col1, col2 in combinations(cols, 2):
        #drop NAs because replacing them with Missing data means
        #that columns that are normally linked, won't be (Missing data will
        #appear for multiple "parent" columns)
        pair_df = df[[col1, col2]].dropna()

        #check again if after dropping NAs, the result is a single value column
        #even though there is a test that fails without this line, 286 is still
        #reported as not being covered so there is a pragma to get 100% coverage
        if pair_df[col1].nunique() == 1 or pair_df[col2].nunique() == 1:
            continue # pragma: no cover

        #1:many relationship exists for one of two columns
        if ((
                pair_df.groupby(col1)[col2].nunique().max() == 1 and
                pair_df.groupby(col2)[col1].nunique().max() > 1
            )
        or (
                pair_df.groupby(col1)[col2].nunique().max() > 1 and
                pair_df.groupby(col2)[col1].nunique().max() == 1
            )):

        #ancestor (1 in 1:many pair) is appened first
            if pair_df.groupby(col1)[col2].nunique().max() > 1:
                linked.append((col1, col2))

            else:
                linked.append((col2, col1))

    return linked

def find_pair_linked_columns(df, ignore_cols=None, dict_output=False):
    '''
    Given a dataframe df, return a list
    of tuples with column names where each value in
    one column is always paired with the
    same value in another.

    Returns a list of lists where the first column
    in the tuple is the reference one that has the weights
    and whose parameter values cascade down to other
    linked columns.

    Currently, reference column is decided based on
    the length of its values; codes and other identifiers
    tend to have shorter values.
    '''

    linked = []
    all_cols = set(df.columns)

    if ignore_cols:
        all_cols = all_cols - set(ignore_cols)

    #single value, numeric and datetime columns are ignored
    cols = [col for col in all_cols if
    df[col].nunique() > 1 and col not in df.select_dtypes(include=[np.number, "datetime"])
    ]

    #combinations produce a pair only once (AB, not AB + BA)
    for col1, col2 in combinations(cols, 2):

        if (
                df.groupby(col1)[col2].nunique().max() == 1 and
                df.groupby(col2)[col1].nunique().max() == 1
            ):
            #column with a higher average value length is appended first
            #so that codes are paired with descriptions
            if (
                sum(map(len, df[col1].map(str).unique())) / df[col1].nunique() >
                sum(map(len, df[col2].map(str).unique())) / df[col2].nunique()
            ):

                linked.append([col1, col2])

            else:

                linked.append([col2, col1])

    # first element in the group is parent, rest are paired children
    # [[loc_name, loc_code], [hb_name, hb_code]]
    pairs = _merge_common_member_tuples(linked)

    # dict_output:
    # {
    #   column:
    #       {"paired_values":
    #           { child: [child value per parent category] } | None,
    #       "parent": parent_column | None
    #       }
    # }
    if dict_output is True:
        dict_pairs = _build_paired_values(df, pairs)
        return dict_pairs

    return pairs

def _build_paired_values(df, pairs):
    '''
    Convert [[parent, child_1, child_2], ...] groups into a per-column lookup:

        {column: {"paired_values": {child: [child value per parent category]} | None,
                  "parent": parent_column | None}}

    - parent columns:   paired_values is a dict, parent is None
    - child columns:    paired_values is None,   parent is the parent's name
    - unpaired columns: both are None

    Lists align by position with the parent's category_names: real categories
    sorted, plus a trailing MISSING_DATA_STR entry if (and only if) the parent
    has nulls, which is exactly when from_data puts MISSING in category_names.
    '''
    result = {col: {"paired_values": None, "parent": None} for col in df.columns}

    for parent, *children in pairs:
        # guard only reachable if caller broke the contract
        if not children: #pragma: no cover
            continue

        grouped = df.groupby(parent, observed=True)[children]   # null parents are skipped

        # first() skips nulls, so x wins over NaN within a parent value
        parent_child_df = grouped.first().reset_index().astype(str)
        parent_child_df = parent_child_df.sort_values(parent, kind="mergesort")

        paired = {c: parent_child_df[c].tolist() for c in children}

        # the null parent row is last in category_names and carries MISSING in every child
        if df[parent].isna().any():
            for values in paired.values():
                values.append(MISSING_DATA_STR)

        result[parent]["paired_values"] = paired
        for child in children:
            result[child]["parent"] = parent

    return result

# INNER MODULE METHODS & CLASSES
# ==============================
class _CustomDict(defaultdict):
    '''
    Merging tuples involves sets which in turn involves arbitrary
    sort order, breaking the parent-child relationships of the
    initial pairs (Location Code, Location Desc).

    Here we monkey-patch default dict so that on encountering a missing
    key, the factory can make use of that key and create a custom
    ordering list allowing us to recall the original sort order of the tuples
    after they have been merged.

    Key-value pairs look like {"A": [n, "A"]} where n is the "A"s position
    in the pecking order of columns.
    '''

    def __init__(self, f_of_x):
        super().__init__(None) # base class doesn't get a factory
        self.f_of_x = f_of_x # save f(x)
    def __missing__(self, key): # called when a default needed
        ret = self.f_of_x(key) # calculate default value
        self[key] = ret # and install it in the dict
        return ret

class _LinkedDataGenerator:
    '''
    Generating data for linked columns is more challenging because
    columns in the same linked group can follow different rules,
    depending on the number of unique values and their anonymising
    pattern.

    The example used throughout is a group of ["board", "site"], ordered from parent
    to child, where board North has sites Ash and Cedar and board South has Birch
    and Dune.

    Where values and probabilities come from
    ----------------------------------------
    source data      : what the spec was generated from. A spec built by hand has none.
    original_values  : a column's table in the spec: its values, their probabilities
                       and weights, with Missing data as the last row. Columns with
                       more uniques than inline_limit have a marker string instead.
    anonymising set  : "random" reuses the source values; a DB set, like mountains,
                       replaces them with its own (board -> range, site -> peak).
    sql_df           : the valid parent / child combinations that rows are drawn
                       from. For "random", the source combinations saved in the temp
                       table; for a DB set, rows of that set.

    Scenarios
    ---------
    The base column is the most granular column with an original_values table. Its
    probabilities drive the generation.

        1 : neither board nor site has a table    -> uniform draw from sql_df
        2 : only board has one (base = board)     -> draw boards by probability, then
                                                     sites uniformly within each board
        3 : site has one (base = site)            -> draw sites by probability and
                                                     look up each site's board

    What a DB set adds
    ------------------
    The set usually has far more values than the spec asks for, so before any of the
    scenarios run:

        1. original_values are cut to the column's uniques (_trim_original_values)
        2. sql_df is cut to the uniques of every linked column (select_db_values)

    DB values then stand in for the spec's values by position: the first row of
    original_values becomes the first selected DB value, and so on. Names are never
    matched, so Ash and Cedar aren't necessarily under the same range. If board also
    has probabilities, its split is kept (apply_parent_probabilities).
    '''

    def __init__(self, spec_dict, linked_group: tuple[int, list[str]], num_rows):

        self.spec_dict = spec_dict
        self.rng = spec_dict["_rng"]
        self.linked_group = linked_group
        self.linked_cols = linked_group[1]
        #take the root name of the set (mountains in case of mountains.peak)
        self.anon_set = (
            spec_dict["columns"][self.linked_cols[0]]["anonymising_set"].split(".")[0])

        self.id = self.spec_dict["metadata"]["id"]
        self.num_rows = num_rows
        self.base_col = None
        self.base_col_pos = None
        self.scenario = None
        self.base_col_unique_count = None
        self.table_name = None
        self.sql_df = None
        self.linked_df = None

        #find the FIRST "base_col" with weights, starting from the end of the list
        #weights and probabilities are only there for columns whose
        #unique count <= inline limit and which don't draw values from a DB set
        for i, col_name in enumerate(reversed(self.linked_cols)):

            if is_paired(spec_dict, col_name):
                continue

            if has_inline_values(spec_dict, col_name):
                self.base_col = col_name
                self.base_col_pos = len(self.linked_cols) - (i + 1)
                self.base_col_unique_count = spec_dict["columns"][col_name]["uniques"]
                break

        #if ALL columns in the linked group have more unique values than allowed,
        #generate uniform distribution from the most granular and do upstream lookup
        if not self.base_col:
            self.base_col = self.linked_cols[-1]
            self.base_col_pos = -1
            self.base_col_unique_count = spec_dict["columns"][self.base_col]["uniques"]
            self.scenario = 1

        elif self.base_col == self.linked_cols[-1]:
            self.scenario = 3
        else:
            self.scenario = 2

        #all relevant linked data is pulled from SQL into sql_df attribute
        self.sql_df = self.build_sql_dataframe()

        # "random" reuses the source values, which may need cutting down too
        self._kept_values = {}
        if self.anon_set == "random":
            self.sql_df = self.select_source_values()

        # a DB set usually has more values than the spec asks for, so all three
        # scenarios may need it, and original_values, cut down first
        if self.anon_set != "random":
            if self.scenario != 1:
                self._trim_original_values()
            self.sql_df = self.select_db_values()

    def _trim_original_values(self):
        '''
        If uniques was lowered in the spec, drop the surplus rows of the base column's
        original_values (Missing data, the last row, stays). Surplus rows are never
        given a DB value, so their original values would end up in the output.

        Only used in scenarios 2 and 3, where the base column is sure to have a table.
        '''

        column = self.spec_dict["columns"][self.base_col]
        orig_df = column["original_values"]
        surplus = orig_df.index[self.base_col_unique_count:-1]
        column["original_values"] = orig_df.drop(surplus)

    def select_db_values(self):
        '''
        Cut a DB set down so that each linked column has the number of unique values
        it asks for in the spec, shared between parents in the same proportions as in
        the source data.

        Without source data (a hand-built spec), children are shared out evenly.

        The set is returned unchanged if the scenario would get the numbers right
        anyway, which keeps the output for such specs as it was. It's also returned
        unchanged, with a warning, if it can't provide the numbers asked for.

        For example, the spec asks for 2 boards and 4 sites, mapped to mountains:
        taking the first 4 peaks would give 4 sites that are all in the Alps, so only
        1 board. Instead, 2 ranges and 2 peaks in each are selected.

        The work is done in two steps:

            _shape_hierarchy : how many children each parent should have
            _match_hierarchy : which DB rows can be arranged in that shape

        Returns
        -------
        A dataframe with the columns of sql_df.
        '''

        def _has_requested_uniques(df, cols, expected_uniques):
            return [df[c].nunique() for c in cols] == expected_uniques

        columns = self.spec_dict["columns"]
        cols = [c for c in self.linked_cols if not is_paired(self.spec_dict, c)]
        uniques = [columns[c]["uniques"] for c in cols]

        # "used" is what the scenario would draw from if we changed nothing:
        # scenario 1 draws from the whole set; 2 and 3 from the first N base values
        used = self.sql_df
        if self.scenario in (2, 3):
            first_n = used[self.base_col].unique()[:self.base_col_unique_count]
            used = used[used[self.base_col].isin(first_n)]

        # check if the used SQL DF has matching number of uniques across all cols
        # or any of the linked columns has zero uniques meanings an all-null column
        if _has_requested_uniques(used, cols, uniques) or 0 in uniques:
            return self.sql_df

        # We can't use self.sql_df AS IS so have to adjust it to make sure we
        # arrive at the requested combination of uniques across all linked cols
        # raise a UserWarning if unable to.
        # "source" is only used to count how many children each parent has; an
        # empty table means equal shares. Its values never reach the output.
        table_name = f"temp_{self.id}_{self.linked_group[0]}"

        source = (
            query_exhibit_database(table_name) if check_table_exists(table_name)
            else pd.DataFrame(columns=cols)
        )

        if set(cols).issubset(source.columns):

            # nulls are added later, according to miss_probability
            source = source.loc[(source[cols] != MISSING_DATA_STR).all(axis=1), cols]
            source = source.drop_duplicates(subset=[cols[-1]])

            # "pool" is what we can choose from: one row per value of the last column.
            # limits are, per column, the most values that fit under one parent (for
            # the first column, the number of values it has)
            pool = self.sql_df.drop_duplicates(subset=[cols[-1]])
            limits = [pool[cols[0]].nunique()] + [
                pool.groupby(cols[:i])[cols[i]].nunique().max()
                for i in range(1, len(cols))
            ]

            shape = _shape_hierarchy(source, cols, uniques, limits)

            if shape is not None:

                matches = _match_hierarchy(shape, pool, cols)

                if matches is not None:

                    result = pool.loc[[matches[i] for i in shape.index]]

                    # final guard before returning
                    if _has_requested_uniques(result, cols, uniques):
                        # scenarios rely on the index matching row positions
                        return result.reset_index(drop=True)

        warnings.warn(
            f"Couldn't get the number of unique values in {', '.join(cols)} that the "
            f"spec asks for from {self.anon_set}, so the numbers may differ.",
            UserWarning
        )

        return self.sql_df

    def select_source_values(self):
        '''
        For "random" columns: if uniques was lowered for any linked column, cut
        sql_df and original_values down to the values that are kept.

        Columns are handled parent first. Every parent that's kept gets its first
        child, and the remaining places are filled with the next children in order.
        "Order" is the sorted order of the source values. Rows of original_values are
        matched to them by position, as in alias_linked_column_values, so values that
        were renamed in the spec are handled too.

        For example, board X has sites X0, X1 and X2 and board Y has site Y0:

            uniques             sites kept
            board 2, site 2  :  X0, Y0      (not X0, X1: board Y needs a site)
            board 1, site 3  :  X0, X1, X2
            board 1, site 4  :  ValueError, board X only has three sites
            board 2, site 1  :  ValueError, each board needs a site

        Missing data isn't counted in uniques and is always kept.

        Returns
        -------
        sql_df, unchanged if no uniques were lowered.
        '''

        columns = self.spec_dict["columns"]
        cols = [c for c in self.linked_cols if not is_paired(self.spec_dict, c)]

        def _ordered_values(col):
            # rows of original_values stand for the sorted source values, by position
            # (they might have been renamed), so there must be one for each value in
            # the DB. Columns over the inline_limit only have a marker string.
            orig_df = columns[col].get("original_values")
            values = sorted(set(self.sql_df[col]) - {MISSING_DATA_STR})

            # the last row is Missing data, which isn't one of the values
            if isinstance(orig_df, pd.DataFrame) and len(orig_df) - 1 != len(values):
                raise ValueError(
                    f"original_values of {col} must list all {len(values)} values "
                    f"saved in the DB, but lists {len(orig_df) - 1}. Rows can be "
                    "renamed, but not added or deleted: to use fewer values, lower "
                    "uniques.")

            return values

        order = {col : _ordered_values(col) for col in cols}

        if all(columns[col]["uniques"] >= len(order[col]) for col in cols):
            return self.sql_df

        result = self.sql_df
        parent, parents = None, []

        for col in cols:

            n = columns[col]["uniques"]
            present = set(result[col])
            values = [x for x in order[col] if x in present]

            # the first child of each parent; a parent might only have missing data
            first = []
            for value in parents:
                children = set(result.loc[result[parent] == value, col])
                first.extend([x for x in values if x in children][:1])

            if n > len(values):
                within = f" under the {parent} values that are kept" if parent else ""
                raise ValueError(
                    f"Can't generate {n} unique values for {col}: there are only "
                    f"{len(values)}{within}.")

            if n < max(len(first), 1):
                raise ValueError(
                    f"Can't generate {n} unique values for {col}: at least "
                    f"{max(len(first), 1)} are needed, one for each {parent or col}.")

            others = [x for x in values if x not in first]
            parent, parents = col, first + others[:n - len(first)]
            parents = [x for x in values if x in parents]
            result = result[result[col].isin(parents + [MISSING_DATA_STR])]

        # original_values of the dropped values go too; Missing data is the last row
        for col in cols:
            kept = set(result[col])
            self._kept_values[col] = [x for x in order[col] if x in kept]
            orig_df = columns[col].get("original_values")

            if isinstance(orig_df, pd.DataFrame):
                rows = [i for i, x in enumerate(order[col]) if x in kept]
                columns[col]["original_values"] = orig_df.iloc[rows + [-1]]

        # scenarios rely on the index matching row positions
        return result.reset_index(drop=True)

    def build_sql_dataframe(self):
        '''
        Values for linked columns can be drawn either from the original values stored
        in the linked group's table or they can be drawn from a pre-defined set, like
        mountaints or patients. You can also specify that only certain columns are
        extracted, like CHI number and age, even though the full patients set contains
        other columns like first and last names, etc.
        '''

        if self.anon_set != "random":
            #either all linked columns are the same (mountains) or
            #each column is explicitly mapped to a SQL table column
            #like mountains.range and mountaints.peak. Validator will
            #error out when linked columns don't share the root table
            #or when there is a mix of notations.

            sql_df = query_exhibit_database(self.anon_set)
            filter_cols = []

            for col in self.linked_cols:

                # paired column can either have a matching DB name or use an alias from the
                # optional db_column_name attribute
                if is_paired(self.spec_dict, col):
                    if (alias_name := self.spec_dict["columns"][col].get("db_column_name", None)):
                        filter_cols.append(alias_name)
                    continue

                col_anon_set = self.spec_dict["columns"][col]["anonymising_set"]

                #spec column has a dot notation to reference a specific SQL column
                if col_anon_set != self.anon_set:
                    filter_cols.append(col_anon_set.split(".")[1])

            if filter_cols:
                sql_df = sql_df[filter_cols]

            #rename SQL columns to linked_group cols
            sql_df.columns = self.linked_cols

        else:
            #column names match the spec
            table_name = f"temp_{self.id}_{self.linked_group[0]}"
            sql_df = query_exhibit_database(table_name)

        return sql_df


    def pick_scenario(self):
        '''
        Code path resolver for linked data generation.

        Remember that all linked columns are stored in exhibit DB!

        Currently, there are three scenarios (each with two flavours: random & aliased)
          - values in all linked columns are drawn from uniform distribution
                This happens when the number of unique values in each column
                exceeds the user-specified threshold. In this case, the values
                are stored in exhibit DB and the user has no way to specify bespoke
                probabilities.

          - there ARE user-defined probabilities for ONE of the linked columns,
            but it's not the most granular column in the group, like NHS Board
            in the NHS Board + Hospital linked group.
                For this scenario, we need to respect the probabilities of the
                given column and only draw from uniform distribution AFTER we
                generated the probability-driven values of the base column.

          - The most granular column in the group has user-defined probabilities,
            like Hospital in the NHS Board + Hospital linked group.
                This scenario is the easiest one because once we generate values
                for the base column, the rest of the linked columns can be derived

        Parameters
        ----------
        None

        Returns
        -------
        pd.DataFrame with linked data

        Because of multiple return points inside each scenario,
        it's cleaner to add paired columns in this portion of
        the code.
        '''

        if self.scenario == 1:
            linked_df = self.scenario_1()
            result = self.add_paired_columns(linked_df)

            return result

        if self.scenario == 2:
            linked_df = self.scenario_2()
            linked_df = self.alias_linked_column_values(linked_df)
            result = self.add_paired_columns(linked_df)

            return result

        if self.scenario == 3:
            linked_df = self.scenario_3()
            linked_df = self.alias_linked_column_values(linked_df)
            result = self.add_paired_columns(linked_df)

            return result

        return None # pragma: no cover

    def alias_linked_column_values(self, linked_df):
        '''
        If anonymising set is random and a linked column has "original values"
        in the spec, we must respect any user-made changes to values. The linked
        dataframe is still generated using original values, but if those are changed
        by the user, we will alias the originals to match.

        Original_values are in sorted order (except for Missing data which is always
        last), which means that we can sort the original linked values from exhibit DB
        the same way and map the values in LINKED_DF (which might or might not have
        ALL of original values due to probability vectors) to the user-edited ones
        from the spec (and not from the DB as would be the case normally)

        There is an edge case of when user deletes or adds a row in the spec which
        would mean the number of "aliases" won't match the number of "originals" put
        and then extracted from exhibit DB.

        Make changes in-place
        '''
        # we need original values to act as reference and self.sql_df can be mountains
        # or other aliased dataset.
        linked_table_name = f"temp_{self.id}_{self.linked_group[0]}"

        for linked_col in self.linked_cols:

            anon_set = self.spec_dict["columns"][linked_col]["anonymising_set"]
            orig_vals = self.spec_dict["columns"][linked_col]["original_values"]

            if anon_set == "random" and isinstance(orig_vals, pd.DataFrame):

                #we need to drop missing data placeholder prior to sorting to
                #avoid it messing up the aliasing mappings which rely on two sets
                #of column names being in the same order.
                original_col_values = sorted(
                    query_exhibit_database(
                        table_name=linked_table_name,
                        column=linked_col.replace(" ", "$"),
                        exclude_missing=True
                    )[linked_col])

                # if uniques was lowered, only the kept values have rows left
                kept = getattr(self, "_kept_values", {}).get(linked_col)
                if kept is not None:
                    original_col_values = kept

                #potentially, user-edited; Missind data always last
                current_col_values = orig_vals[linked_col][:-1]

                repl_dict = dict(
                    zip(
                        original_col_values,
                        current_col_values
                    )
                )

                linked_df[linked_col] = linked_df[linked_col].map(repl_dict)

        return linked_df

    def scenario_1(self):
        '''
        Values in all linked columns are drawn from a uniform distribution,
        excluding Missing data which is in SQL DB, last. Potentially need to
        pop it and reinsert since order isn't always guaranteed.
        '''

        # the temp table of source values ends with a Missing data row; DB sets don't
        pool_size = len(self.sql_df) - (self.sql_df.iloc[-1, -1] == MISSING_DATA_STR)
        idx = self.rng.choice(pool_size, self.num_rows)

        anon_list = [self.sql_df.iloc[x, :].values for x in idx]

        linked_df = pd.DataFrame(columns=self.linked_cols, data=anon_list)

        return linked_df

    def scenario_2(self):
        '''
        There ARE user-defined probabilities for ONE of the linked columns,
        but it's not the most granular column in the group. Remember, that
        this column will be the first FROM THE END of the linked columns group.

        To make things simpler, we don't generate non-user defined columns
        individually, instead we generate all of them at once, using the indices
        and sizes of the base column's probabilistically drawn values.
        '''

        base_col_vals = None
        base_col_df = self.spec_dict["columns"][self.base_col]["original_values"][:-1]
        base_col_prob = np.array(base_col_df["probability_vector"]).astype(float)

        if base_col_prob.sum() != 1:
            base_col_prob /= base_col_prob.sum()

        if self.anon_set != "random":
            #replace original_values with anonymised aliases for weights_table
            #except for the Missing data which is a special value and is always last
            #we only do it for the column with actual probabilities / weights, not
            #the child columns which won't have continuous column weights.

            orig_df = self.spec_dict["columns"][self.base_col]["original_values"]
            repl = self.sql_df[self.base_col].unique()[0:self.base_col_unique_count]
            aliases = dict(zip(orig_df[self.base_col].values[:-1], repl))
            aliased_df = orig_df.map(lambda x: aliases.get(x, x))
            self.spec_dict["columns"][self.base_col]["original_values"] = aliased_df
            base_col_vals = aliased_df[self.base_col].iloc[:-1].unique()

        # original values are only in SQL; spec might have been modified
        if base_col_vals is None:
            base_col_vals = (
                self.sql_df[self.base_col]
                .loc[lambda x: x != MISSING_DATA_STR]
                .sort_values()
                .unique()[0:self.base_col_unique_count])

        if self.anon_set != "random":
            base_col_prob = self.apply_parent_probabilities(base_col_vals, base_col_prob)

        base_col_series = pd.Series(
            data=self.rng.choice(
                a=base_col_vals,
                size=self.num_rows,
                p=base_col_prob),
            name=self.base_col
        )

        # once we've satisfied the probabilities of the base column,
        # all we need to do is to generate random uniform indices of
        # rows to match the generated values, sized accordingly.

        # make sure we sorted the value_counts to keep RNG consistent
        base_col_counts = base_col_series.value_counts().sort_index()

        sub_dfs = []

        for base_col_value, size in base_col_counts.items():

            pool_of_idx = (
                self.sql_df[self.sql_df[self.base_col] == base_col_value].index)
            rnd_idx = self.rng.choice(a=pool_of_idx, size=size)
            sub_dfs.append(
                self.sql_df[self.linked_cols].iloc[rnd_idx])

        result = pd.concat(sub_dfs)

        return result

    def scenario_3(self):
        '''
        base_col has original_values, AND it's the most granular column
        Rows of a "random" column's original_values can be renamed, but adding or
        deleting them raises a ValueError (see select_source_values).
        '''

        base_col_vals = None
        base_col_df = self.spec_dict["columns"][self.base_col]["original_values"][:-1]
        base_col_prob = np.array(base_col_df["probability_vector"]).astype(float)

        if base_col_prob.sum() != 1:
            base_col_prob /= base_col_prob.sum()

        if self.anon_set != "random":

            orig_df = self.spec_dict["columns"][self.base_col]["original_values"]
            repl = self.sql_df[self.base_col].unique()[0:self.base_col_unique_count]
            aliases = dict(zip(orig_df[self.base_col].values[:-1], repl))
            aliased_df = orig_df.map(lambda x: aliases.get(x, x))
            self.spec_dict["columns"][self.base_col]["original_values"] = aliased_df
            base_col_vals = aliased_df[self.base_col].iloc[:-1].unique()

        # original values are only in SQL; spec might have been modified
        # it's important to sort to make sure values align
        if base_col_vals is None:
            base_col_vals = (
                self.sql_df[self.base_col]
                .loc[lambda x: x != MISSING_DATA_STR]
                .sort_values()
                .unique()[0:self.base_col_unique_count])


        if self.anon_set != "random":
            base_col_prob = self.apply_parent_probabilities(base_col_vals, base_col_prob)

        base_col_series = pd.Series(
            data=self.rng.choice(
                a=base_col_vals,
                size=self.num_rows,
                p=base_col_prob),
            name=self.base_col
        )

        #join all left-side columns to base_col_series
        #WILL PRODUCE NULLS IF BASE_COL_SERIES IS ALIASED IN THE SPEC!
        linked_df = pd.merge(
                left=base_col_series,
                right=self.sql_df.drop_duplicates(subset=[self.base_col], keep="last"),
                how="left",
                on=self.base_col
            )

        return linked_df

    def apply_parent_probabilities(self, base_col_vals, base_col_prob):
        '''
        Adjust the base column's probabilities so that parent columns with their own
        probabilities in the spec keep their split. The base column's probabilities
        then only divide up each parent's share between its children.

        As with the base column, DB values replace a parent's original_values by
        position, so no knowledge of which names belonged together is needed.

        For example, board has North 0.9 and South 0.1, and North becomes Alps. The
        first two sites, Ash and Birch, are given Alpine peaks:

            site    site prob   range      share of range   range prob   result
            Ash     0.45        Alps       0.9              0.9          0.81
            Birch   0.05        Alps       0.1              0.9          0.09
            Cedar   0.45        Caucasus   0.9              0.1          0.09
            Dune    0.05        Caucasus   0.1              0.1          0.01

        The boards keep their 0.9 / 0.1 split, but the sites' own probabilities only
        hold relative to other sites on the same board.

        Parameters
        ----------
        base_col_vals : DB values of the base column
        base_col_prob : their probabilities, in the same order

        Returns
        -------
        np.ndarray of adjusted probabilities, in the order of base_col_vals
        '''

        # one row per base column value, to look up each value's parents
        nodes = (
            self.sql_df[self.sql_df[self.base_col].isin(base_col_vals)]
            .drop_duplicates(subset=[self.base_col]))
        probs = pd.Series(base_col_prob, index=base_col_vals)

        # lowest parent first, so that the split higher up is applied last and holds
        for col in reversed(self.linked_cols[:self.base_col_pos]):

            column = self.spec_dict["columns"][col]
            orig_df = column.get("original_values")

            # parents over the inline_limit have no probabilities to apply
            if not isinstance(orig_df, pd.DataFrame):
                continue

            db_values = nodes[col].unique()
            # as for the base column, surplus rows go if uniques was lowered
            orig_df = orig_df.drop(orig_df.index[column["uniques"]:-1])

            # pairing by position needs one row for each DB value (-1 is Missing data)
            if len(orig_df) - 1 != len(db_values):
                continue

            # using DB names also lets the parent's numerical weights apply
            aliases = dict(zip(orig_df[col].iloc[:-1], db_values))
            column["original_values"] = orig_df.map(
                lambda x, names=aliases: names.get(x, x))

            shares = pd.Series(
                orig_df["probability_vector"].iloc[:-1].astype(float).to_numpy(),
                index=db_values)
            # within: each value's share of its parent; multiplied by the parent's share
            parent = nodes.set_index(self.base_col)[col].loc[base_col_vals]
            within = probs / probs.groupby(parent).transform("sum")
            adjusted = within.fillna(0) * parent.map(shares)

            # if every probability is zero there is nothing to rescale, so keep probs
            if adjusted.sum():
                probs = adjusted / adjusted.sum()

        return probs.to_numpy()

    def add_paired_columns(self, linked_df):
        '''
        Doc string
        '''

        if self.anon_set != "random":

            for c in self.linked_cols:

                #just generate a DF with duplicate paired columns
                for pair in self.spec_dict["columns"][c]["paired_columns"] or []:

                    #overwrite linked_df
                    linked_df = pd.concat(
                        [linked_df, pd.Series(linked_df[c], name=pair)],
                        axis=1
                    )

            return linked_df

        #if anonimysing set IS random
        for c in self.linked_cols:

            paired_columns_lookup = _create_paired_columns_lookup(self.spec_dict, c)

            if paired_columns_lookup is not None:

                linked_df = pd.merge(
                    left=linked_df,
                    right=paired_columns_lookup,
                    how="left",
                    on=c)

        return linked_df

def _source_positions(source, cols):
    '''
    Describe each source row by position instead of values, starting from zero.
    Values are numbered in sorted order, separately under each parent.

    For example:

        board   site            position
        North   Ash       ->    (0, 0)
        North   Cedar     ->    (0, 1)
        South   Birch     ->    (1, 0)
        South   Dune      ->    (1, 1)

    This leaves only the shape of the hierarchy, which is all we need to copy.
    '''

    rows = list(source[cols].itertuples(index=False, name=None))
    children = defaultdict(set)

    for row in rows:
        for depth, value in enumerate(row):
            children[row[:depth]].add(value)

    places = {
        parent: {value: i for i, value in enumerate(sorted(values))}
        for parent, values in children.items()
    }

    return [
        tuple(places[row[:depth]][value] for depth, value in enumerate(row))
        for row in rows
    ]

def _shape_hierarchy(source, cols, uniques, limits):
    '''
    Plan a hierarchy with the requested number of unique values in each column, where
    every parent has at least one child and children are shared out in proportion to
    the source data. When the numbers are the same as in the source, so is the shape.

    Parameters
    ----------
    source  : source combinations of cols; empty if there's no source data
    cols    : linked columns, parent first
    uniques : how many unique values each column needs
    limits  : the most values of each column that fit under one parent

    Returns a dataframe of positions (see _source_positions), one row per value of
    the last column, or None if the numbers aren't possible.

    For example, if in original data, you have 2 boards: X and Y, with linked sites
    spread out like so: X0-X5 and Y0-Y1, then this function will return a DataFrame:
        board  site
        0     0
        0     1
        0     2
        0     3
        0     4
        0     5
        1     0
        1     1

    With the same source data, asking for other numbers of sites gives:

        4 sites  : 3 for the first board, 1 for the second
        16 sites : 10 and 6, if no board can have more than 10 (12 and 4 otherwise)
    '''

    positions = _source_positions(source, cols)
    nodes = [()]

    for depth, (n, limit) in enumerate(zip(uniques, limits)):

        # number of children each parent has in the source; parents that the source
        # doesn't have (uniques was raised) are treated as having one
        weights = [
            len({p[depth] for p in positions if p[:depth] == node}) or 1
            for node in nodes
        ]

        # every parent needs a child and none can have more than the limit
        if not len(nodes) <= n <= len(nodes) * limit:
            return None

        counts = [1] * len(nodes)

        # hand out the rest one at a time to the parent furthest below its share
        for _ in range(n - len(nodes)):
            i = max(
                (i for i in range(len(nodes)) if counts[i] < limit),
                key=lambda i: weights[i] / (counts[i] + 0.5))
            counts[i] += 1

        nodes = [node + (j,) for node, count in zip(nodes, counts) for j in range(count)]

    return pd.DataFrame(nodes, columns=cols)

def _match_hierarchy(source, pool, cols):
    '''
    Match every row in source to a row in pool so that values which share a parent
    in one also share a parent in the other. Both have cols ordered from ancestor
    to descendant and one row per value of the last column.

    This is so that the selected DB values have the shape planned by _shape_hierarchy.
    Works one column at a time: give each source parent a pool parent that has room
    for all of its children, then do the same for the children.

    For example, a source parent with 6 children can be matched to any mountain range
    (10 peaks each), but one with 12 children can't be matched at all.

    Returns {source index : pool index} or None if pool can't hold the hierarchy.
    '''

    if len(cols) == 1:
        if len(source) > len(pool):
            return None
        return dict(zip(source.index, pool.index))

    col, *rest = cols
    free = [group for _, group in pool.groupby(col, sort=False)]
    result = {}

    # place the biggest source groups first so that small ones don't take their room
    groups = [group for _, group in source.groupby(col, sort=False)]

    for group in sorted(groups, key=len, reverse=True):

        for i, candidate in enumerate(free):

            matches = _match_hierarchy(group, candidate, rest)

            if matches is not None:
                result.update(matches)
                del free[i]
                break

        else:
            return None

    return result

def _merge_common_member_tuples(paired_tuples):
    '''
    Merge tuples while preserving sort order
    (codes are paired with descriptions, not the other way round)

    The position in the original paried_tuples is important:
    it's based on the average length of all values in each column
    so in (Description, Code), Description is meant to go first

    Parameters
    ----------
    paired_tuples : list
        list of pairs of 1:1 linked columns

    Returns
    -------
    A list of tuples where common members have been merged into
    a single new tuple:
    Given [("A","B"), ("B","C"), ("D","E")] we want
    [["A", "B", "C"], ["D", "E"]]
    '''

    original_sort_order = _CustomDict(lambda x: [None, x])
    for a, b in paired_tuples:

        if not original_sort_order[a][0]:
            original_sort_order[a][0] = 0
        else:
            original_sort_order[a][0] -= 1

        if not original_sort_order[b][0]:
            original_sort_order[b][0] = 1

    l = sorted(paired_tuples, key=min)
    queue = deque(l)

    grouped = []
    while len(queue) >= 2:
        l1 = queue.popleft()
        l2 = queue.popleft()
        s1 = set(l1)
        s2 = set(l2)

        if s1 & s2:
            queue.appendleft(s1 | s2)
        else:
            grouped.append(s1)
            queue.appendleft(s2)
    if queue:
        grouped.append(queue.pop())

    #convert back to mutable lists so that we can access indices
    result = [sorted(x, key=lambda x: original_sort_order[x]) for x in grouped]
    return result

def _create_paired_columns_lookup(spec_dict, base_column):
    '''
    Paired columns can either be in SQL or in original_values linked to base_column

    Parameters
    ----------
    spec_dict : dict
        the usual
    base_column : str
        column to check for presence of any paired columns

    Returns
    -------
    A dataframe with base column and paired columns, if any.
    Paired columns are stripped of their "paired_" prefix and
    the $ replacement for joining downstream into the final
    anonymised dataframe
    '''

    #get a list of paired columns:
    pairs = spec_dict["columns"][base_column]["paired_columns"]
    #sanitse base_columns name for SQL
    safe_base_col_name = base_column.replace(" ", "$")

    table_name = f"temp_{spec_dict['metadata']['id']}_{safe_base_col_name}"

    if pairs:
        #check if paired column values live in SQL or are part of original_values
        if exceeds_inline_limit(spec_dict, base_column):

            paired_df = query_exhibit_database(table_name=table_name)
            # DB table contains weights, probability vectors and a missing data row
            # so we need to select only what we need for the lookup
            paired_df = paired_df[
                [safe_base_col_name] + [f"paired_{x}".replace(" ", "$") for x in pairs]
            ].iloc[:-1]

            paired_df.rename(columns=lambda x: x.replace("paired_", ""), inplace=True)
            paired_df.rename(columns=lambda x: x.replace("$", " "), inplace=True)

            return paired_df

        #code to pull the base_column + paired column(s) from original_values
        base_df = spec_dict["columns"][base_column]["original_values"]

        paired_df = (
            base_df[[base_column] + [f"paired_{x}" for x in pairs]]
                .rename(columns=lambda x: x.replace("paired_", ""))
        )

        return paired_df

    return None #pragma: no cover
