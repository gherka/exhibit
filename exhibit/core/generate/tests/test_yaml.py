"""
Test the YAML part of the generation routine
"""

# Standard library imports
import itertools
import re
import tempfile
import unittest
from pathlib import Path

# External library imports
import numpy as np
import pandas as pd
import yaml

# Exhibit imports
from exhibit.core.exhibit import Exhibit
from exhibit.core.spec import CategoricalColumn, ExhibitSpec, NumericalColumn
from exhibit.core.sql import query_exhibit_database
from exhibit.sample.sample import prescribing_data as ref_df
from exhibit.db import db_util

class TestYAML(unittest.TestCase):
    """
    Tests for the YAML spec: writing it from data, and generating data from it
    after the kind of edits a user would make by hand.
    """

    @classmethod
    def setUpClass(cls):
        """
        Create a list of tables to drop after reference tests finish.
        """

        cls._temp_tables = []

    @classmethod
    def tearDownClass(cls):
        """
        Clean up local exhibit.db from temp tables.
        """

        db_util.drop_tables(cls._temp_tables)

    @staticmethod
    def _null_column(yml, col):
        """
        Return the YAML with miss_probability set to 1 for the given column col.
        """

        # The bracketed group is kept as it is (\g<1>) and covers:
        #   "\n  {col}:\n"          the column's own heading, indented by 2 spaces
        #   "(?:    .*\n)*?"        as few 4-space indented lines as needed, so the
        #                           match can't run on into the next column
        #   "    miss_probability: " the key we're after
        # The final ".*" is the old value, which gets replaced by 1
        pattern = rf"(\n  {col}:\n(?:    .*\n)*?    miss_probability: ).*"

        return re.sub(pattern, r"\g<1>1", yml)

    @staticmethod
    def _set_column_key(yml, col, key, value):
        """
        Return the YAML with key set to value for the given column col. The key has to be
        in the column's section already. Same approach as _null_column above.
        """

        pattern = rf"(\n  {col}:\n(?:    .*\n)*?    {key}: ).*"

        return re.sub(pattern, rf"\g<1>{value}", yml)

    def _generate(self, df, anon_set=None, null_col=None, inline_limit=50, edit=None,
            save_probabilities=None):
        """
        Generate a spec from df, edit its YAML and generate data from the result.
        Returns None if the edited spec fails validation.

        edit is for any other change a user might make: a function that takes
        the YAML string and returns the edited YAML string.
        """

        with tempfile.TemporaryDirectory() as td:
            spec_path = Path(td, "spec.yml")

            source = Exhibit(
                command="fromdata", source=df, output=spec_path,
                inline_limit=inline_limit, save_probabilities=save_probabilities)
            source.read_data().generate_spec()
            source.write_spec()

            # save table name for clean-up as part of test tear down
            self._temp_tables.append(source.spec.metadata["id"])

            # make the changes a user would make by hand, then save the file again
            yml = spec_path.read_text()

            if anon_set:
                yml = yml.replace(
                    "anonymising_set: random", f"anonymising_set: {anon_set}")

            if null_col:
                yml = self._null_column(yml, null_col)

            if edit:
                yml = edit(yml)

            spec_path.write_text(yml)

            target = Exhibit(command="fromspec", source=spec_path, output="dataframe")
            target.read_spec()

            if not target.validate_spec():
                return None

            target.execute_spec()

        return target.anon_df

    def test_generate_spec_returns_valid_yaml(self):
        """
        A spec created from data is written as YAML that parses into a dictionary.
        """

        espec       = ExhibitSpec.from_data(ref_df)
        espec_dict  = espec.to_dict()
        yaml_output = espec.to_yaml()

        table_id = espec_dict["metadata"]["id"]

        #save ID to tidy up temp columns created as part of testing
        self._temp_tables.append(table_id)

        self.assertIsInstance(yaml.safe_load(yaml_output), dict)

    def test_null_columns_generate_without_affecting_others(self):
        """
        Columns empty in the source, or nulled by setting miss_probability to 1,
        come out all null without adding nulls to other columns or changing the
        numerical total.
        """

        df = pd.DataFrame({
            "empty"      : pd.Series([None] * 200, dtype=object),
            "empty_date" : pd.Series([pd.NaT] * 200, dtype="datetime64[ns]"),
            "flag"       : ["x", "y"] * 100,
            # over inline_limit, and unrelated to flag so that they are not linked
            "stored"     : [f"v{i // 2 % 10}" for i in range(200)],
            "num"        : range(1, 201),
        })

        result = self._generate(df, null_col="flag", inline_limit=5)

        for col in ["empty", "empty_date", "flag"]:
            with self.subTest(col):
                self.assertTrue(result[col].isna().all())

        # the Missing data row of a stored column mustn't be sampled as a value
        self.assertFalse(result["stored"].isna().any())
        self.assertEqual(result["num"].sum(), df["num"].sum())

    def test_bare_set_name_needs_a_linked_or_paired_column(self):
        """
        A bare set name ("mountains") works for linked and paired columns, whose
        position says which table column to use, and is rejected for a single
        column where it would be ambiguous.
        """

        codes = ["v1", "v2", "v3", "v4"] * 25
        linked = pd.DataFrame({
            "board" : ["A", "A", "B", "B"] * 25, "hosp" : codes, "num" : range(100)})
        # the longer values make "label" the parent of the pair
        paired = pd.DataFrame({
            "label" : ["long-" + x for x in codes], "code" : codes, "num" : range(100)})

        table = query_exhibit_database("mountains")
        valid_pairs = set(zip(table["range"], table["peak"]))

        for df, first, second in [
            (linked, "board", "hosp"), (paired, "label", "code")]:
            for limit in [50, 1]:
                with self.subTest(first, inline_limit=limit):
                    result = self._generate(df, "mountains", inline_limit=limit)

                    for pair in zip(result[first], result[second]):
                        self.assertIn(pair, valid_pairs)

        # on its own, "mountains" could mean the range or the peak
        with self.subTest("unlinked"):
            single = linked[["board", "num"]]
            with self.assertRaisesRegex(ValueError, "mountains"):
                self._generate(single, "mountains", inline_limit=1)

    def test_single_column_can_use_a_db_set(self):
        """
        A single column can draw its values from one column of a DB set, written
        as table.column
        """

        df = pd.DataFrame({"flag" : ["x", "y"] * 50, "num" : range(100)})

        result = self._generate(df, anon_set="birds.common_name")

        birds = query_exhibit_database("birds")
        self.assertTrue(result["flag"].isin(birds["common_name"]).all())

    @staticmethod
    def _skewed_df():
        """
        70% A, 20% B and 10% C, with much higher numbers for A.
        """

        hosp = (["A"] * 7 + ["B"] * 2 + ["C"]) * 60

        return pd.DataFrame({
            "sex"  : ["F", "F", "M"] * 200,
            "hosp" : hosp,
            "num"  : [100 if x == "A" else 10 for x in hosp],
        })

    def _assert_shares_and_weights(self, result, col, skewed=True):
        """
        For skewed sample DF the most common value is still at around 70% and still has the big numbers.
        Pass skewed=False to check the result is uniform (in terms of probabilities and weights)
        """

        shares = result[col].value_counts(normalize=True)
        means = result.groupby(col)["num"].mean()
        expected_shares = [0.7, 0.2, 0.1] if skewed else 1 / result[col].nunique()

        # assert the probabilities
        np.testing.assert_allclose(shares.iloc[:3], expected_shares, atol=0.05)
        # assert the weights; for skewed, num for A is 10 times bigger than for B or C
        if skewed:
            self.assertGreater(means[shares.index[0]], 5 * means[shares.index[1]])
        else:
            self.assertLess(np.ptp(means), max(means) * 0.1)

    def test_db_set_keeps_probabilities_and_weights(self):
        """
        End-to-end using skewed DataFrame to generate an espec, write YAML, modify YAML,
        read it and generate demonstrator data from the modified YAML spec.

        Changing anonymising_set on an inline column (that has original_values as a DataFrame)
        from default random to a DB set renames the values, but keeps their original
        probabilities and weights, including for cross-joined columns, which must
        not show any original category names.
        """

        df = self._skewed_df()
        ranges = set(query_exhibit_database("mountains")["range"])

        def use_db_set(yml):
            return self._set_column_key(
                yml, "hosp", "anonymising_set", "mountains.range")

        def cross_join(yml):
            return self._set_column_key(
                use_db_set(yml), "hosp", "cross_join_all_unique_values", "true")

        result = self._generate(df, edit=use_db_set)

        self.assertTrue(set(result["hosp"]).issubset(ranges))
        self._assert_shares_and_weights(result, "hosp")

        result = self._generate(df, edit=cross_join)

        self.assertEqual(result["hosp"].nunique(), 3)
        self.assertTrue(set(result["hosp"]).issubset(ranges))

        # fewer uniques use the first rows of the table
        def set_uniques(number):
            return lambda yml: self._set_column_key(
                use_db_set(yml), "hosp", "uniques", number)

        result = self._generate(df, edit=set_uniques(2))
        shares = result["hosp"].value_counts(normalize=True)
        means = result.groupby("hosp")["num"].mean()

        self.assertEqual(result["hosp"].nunique(), 2)
        self.assertAlmostEqual(shares.iloc[0], 7 / 9, delta=0.05)
        self.assertGreater(means[shares.index[0]], 5 * means[shares.index[1]])

        # with more requested uniques than available categories in the DB set,
        # the user is warned and we use uniform probabilities and weights
        with self.assertWarnsRegex(UserWarning, "weights are ignored"):
            result = self._generate(df, edit=set_uniques(4))

        self.assertEqual(result["hosp"].nunique(), 4)
        self._assert_shares_and_weights(result, "hosp", skewed=False)

    def test_exhibit_spec_db_set_keeps_probabilities_and_weights(self):
        """
        Check that probabilities and weights in a hand-written ExhibitSpec() behave
        as expected: when using a DB set on a column where the number of categories is
        within inline_limit, original weights and probabilities are used.
        """

        espec = ExhibitSpec()
        espec.metadata["number_of_rows"] = 1000
        espec.metadata["id"] = "dbsetcode"
        espec.constraints["allow_duplicates"] = True
        espec.add_column(NumericalColumn(
            name="num",
            distribution_parameters={"target_sum": 100000, "dispersion": 0}))
        espec.add_column(CategoricalColumn(
            name="hosp",
            category_names=["A", "B", "C"],
            category_probs=[0.7, 0.2, 0.1],
            numerical_weights={"num": [0.9, 0.05, 0.05]},
            anon_set="mountains.range"))
        self._temp_tables.append("dbsetcode")

        result = Exhibit(
            command="fromspec", source=espec.to_dict(), output="dataframe").generate()

        self._assert_shares_and_weights(result, "hosp")

    def test_sql_anonymising_set_uses_probabilities_and_weights(self):
        """
        A column can take its values from a SQL statement:
        weights / probabilities from the original_values still apply
        to the values it returns.

        The generation takes the path of _generate_using_external_table which
        assumes that the aliased column (temp_yaml_sql_lookup.hosp as hosp) is
        the one being used to generate the column category names.

        It also will put the data generated so far into the DB so that it can be
        referenced in the SQL as temp_{id} in this case temp_main.
        """

        db_util.insert_table(
            pd.DataFrame({"sex": list("FFMM"), "hosp": list("ABBC")}),
            "temp_yaml_sql_lookup")
        self._temp_tables.extend(["temp_yaml_sql_lookup", "temp_main"])

        sql = (
            "SELECT temp_main.sex, temp_yaml_sql_lookup.hosp as hosp "
            "FROM temp_main JOIN temp_yaml_sql_lookup "
            "ON temp_main.sex = temp_yaml_sql_lookup.sex")

        def use_sql(yml):
            yml = re.sub(r"\n  id: .*", "\n  id: main", yml)
            return self._set_column_key(yml, "hosp", "anonymising_set", sql)

        result = self._generate(self._skewed_df(), edit=use_sql)

        by_sex = result.groupby("sex")["hosp"].value_counts(normalize=True)
        means = result.groupby("hosp")["num"].mean()

        self.assertEqual(set(result.loc[result["sex"] == "F", "hosp"]), {"A", "B"})
        self.assertGreater(by_sex["F"]["A"], 0.7)
        self.assertGreater(means["A"], 2 * means["B"])

    def test_custom_function_column_with_and_without_weights(self):
        """
        A custom function column can't have original_values DF so
        passing in weights has no effect.
        """

        plain_values = itertools.cycle("xy")
        weighted_values = itertools.cycle("ab")

        espec = ExhibitSpec()
        espec.metadata["number_of_rows"] = 100
        espec.metadata["id"] = "function"
        espec.constraints["allow_duplicates"] = True
        espec.add_column(NumericalColumn(
            name="num",
            distribution_parameters={"target_sum": 10000, "dispersion": 0}))
        espec.add_column(CategoricalColumn(
            name="plain", uniques=2, anon_set=lambda _: next(plain_values)))
        espec.add_column(CategoricalColumn(
            name="weighted",
            category_names=["a", "b"],
            numerical_weights={"num": [0.9, 0.1]},
            anon_set=lambda _: next(weighted_values)))

        result = Exhibit(
            command="fromspec", source=espec.to_dict(), output="dataframe").generate()

        means = result.groupby("weighted")["num"].mean()

        self.assertEqual(set(result["plain"]), {"x", "y"})
        # the 0.9 / 0.1 weights are ignored, so with no dispersion every row gets
        # the same share of target_sum
        self.assertEqual(set(result["weighted"]), {"a", "b"})
        self.assertEqual(means["a"], means["b"])

    def test_cross_join_is_not_valid_for_custom_functions(self):
        """
        We don't know ahead of time what the values are going to be for
        custom functions.
        """

        espec = ExhibitSpec()
        espec.constraints.allow_duplicates = True

        espec.add_column(CategoricalColumn(
            name="plain", uniques=2, cross_join=True, anon_set=lambda _: "x"))

        with self.assertRaisesRegex(ValueError, "isn't supported"):
            Exhibit(
                command="fromspec", source=espec.to_dict(),
                output="dataframe").generate()

    def test_custom_constraint_actions_accepted_by_the_generator(self):
        """
        Every action format that the constraint handler understands passes YAML
        spec validation, as do a blank filter and partition.
        """

        df = self._skewed_df().assign(other=[3, 1, 2] * 200)

        def add_constraints(yml):
            spec = yaml.safe_load(yml)
            spec["constraints"]["custom_constraints"] = {
                "assign" : {
                    "filter"  : "hosp == 'B'",
                    "targets" : {"sex" : "assign_value$U"}},
                "chain" : {
                    "filter"  : "hosp == 'A'",
                    "targets" : {"num" : "sort_descending"}},
                "shift" : {
                    "filter"  : "hosp == 'C'",
                    "targets" : {"num" : "shift_distribution_right"}},
                "blank" : {
                    "filter"    : None,
                    "partition" : None,
                    "targets"   : {"other" : "sort_ascending"}},
            }
            return yaml.safe_dump(spec, sort_keys=False)

        before = self._generate(df)
        result = self._generate(df, edit=add_constraints)

        num = result["num"]

        self.assertTrue((result.loc[result["hosp"] == "B", "sex"] == "U").all())
        self.assertTrue(num[result["hosp"] == "A"].is_monotonic_decreasing)
        self.assertGreater(
            num[result["hosp"] == "C"].mean(),
            before.loc[before["hosp"] == "C", "num"].mean())
        self.assertTrue(result["other"].is_monotonic_increasing)

    def test_linked_db_set_columns_respect_uniques(self):
        """
        Linked columns drawing from a DB set have as many values as they ask for,
        and keep the probabilities of the most granular column.
        """

        board = ["X"] * 90 + ["Y"] * 10
        df = pd.DataFrame({
            "board" : board,
            "site"  : [b + str(i % 2) for i, b in enumerate(board)],
        })

        def use_db_set(yml):
            yml = self._set_column_key(
                yml, "board", "anonymising_set", "mountains.range")
            return self._set_column_key(
                yml, "site", "anonymising_set", "mountains.peak")

        result = self._generate(df, edit=use_db_set)

        self.assertEqual(result["board"].nunique(), 2)
        self.assertEqual(result["site"].nunique(), 4)
        # each board has two sites
        self.assertListEqual(
            result.groupby("board")["site"].nunique().to_list(), [2, 2])
        self.assertGreater(result["board"].value_counts(normalize=True).iloc[0], 0.8)

        mountains = query_exhibit_database("mountains")
        self.assertTrue(
            set(zip(result["board"], result["site"])).issubset(
                set(zip(mountains["range"], mountains["peak"]))))

    def test_linked_db_set_columns_follow_uniques_in_every_scenario(self):
        """
        Which columns are over the inline_limit decides how linked data is generated.
        In every case the output has the uniques in the spec, edited or not, keeps
        the DB set's hierarchy and never shows source values.
        """

        # board X has six sites and most of the rows, board Y has two
        sites = [f"X{i}" for i in range(6)] * 150 + ["Y0", "Y1"] * 50
        df = pd.DataFrame({"board" : [x[0] for x in sites], "site" : sites})

        mountains = query_exhibit_database("mountains")
        db_pairs = set(zip(mountains["range"], mountains["peak"]))

        # nothing over the limit, just site and both columns
        for limit in [50, 3, 1]:
            # unedited, fewer sites and more sites
            for uniques, per_board in [(8, [2, 6]), (4, [1, 3]), (16, [6, 10])]:
                with self.subTest(inline_limit=limit, uniques=uniques):

                    def use_db_set(yml, uniques=uniques):
                        yml = self._set_column_key(
                            yml, "board", "anonymising_set", "mountains.range")
                        yml = self._set_column_key(
                            yml, "site", "anonymising_set", "mountains.peak")
                        return self._set_column_key(yml, "site", "uniques", uniques)

                    result = self._generate(df, inline_limit=limit, edit=use_db_set)
                    # raising uniques above the listed values drops probabilities,
                    # which changes the split between boards, but not the totals
                    counts = result.astype(str).groupby("board")["site"].nunique()

                    self.assertEqual(result["site"].nunique(), uniques)
                    self.assertEqual(len(counts), 2)
                    # board keeps its split wherever its probabilities are in the spec
                    if limit > 1:
                        self.assertAlmostEqual(
                            result["board"].value_counts(normalize=True).iloc[0],
                            0.9, delta=0.05)
                    if uniques <= 8:
                        self.assertListEqual(sorted(counts), per_board)
                    self.assertTrue(set(zip(result["board"], result["site"])) <= db_pairs)

    def test_linked_db_set_that_cannot_provide_the_uniques_warns(self):
        """
        Two mountain ranges have twenty peaks between them.
        """

        sites = [f"X{i}" for i in range(6)] * 15 + ["Y0", "Y1"] * 5
        df = pd.DataFrame({"board" : [x[0] for x in sites], "site" : sites})

        def use_db_set(yml):
            yml = self._set_column_key(
                yml, "board", "anonymising_set", "mountains.range")
            yml = self._set_column_key(
                yml, "site", "anonymising_set", "mountains.peak")
            return self._set_column_key(yml, "site", "uniques", 25)

        with self.assertWarnsRegex(UserWarning, "unique values"):
            self._generate(df, inline_limit=1, edit=use_db_set)

    def test_db_set_with_fewer_uniques_than_categories_warns(self):
        """
        Only the first N rows of original_values are used when uniques is lowered.
        """

        df = pd.DataFrame({"cat" : ["a", "b", "c", "d"] * 25})

        def use_db_set(yml):
            yml = self._set_column_key(yml, "cat", "anonymising_set", "mountains.peak")
            return self._set_column_key(yml, "cat", "uniques", 2)

        with self.assertWarnsRegex(UserWarning, "first 2 are used"):
            result = self._generate(df, edit=use_db_set)

        self.assertEqual(result["cat"].nunique(), 2)

    def test_save_probabilities_with_an_all_null_column(self):
        """
        An edge case that should return an all_null column.
        """

        values = ["v0"] * 13 + [f"v{i}" for i in range(1, 8)]
        df = pd.DataFrame({"cat" : values * 50, "num" : range(1000)})

        # there's nothing to sample from an all-null column
        result = self._generate(
            df, null_col="cat", inline_limit=5, save_probabilities={"cat"})

        self.assertTrue(result["cat"].isna().all())

    def test_cross_join_generates_every_combination(self):
        """
        Columns with cross_join_all_unique_values get every one of their values in
        combination with every other cross-joined column. This works for a single
        column, a parent column that brings its paired columns along and a column
        that is empty in the source data, which stays null, even when every
        categorical column in the spec is cross-joined.
        """

        codes = ["v1", "v2", "v3", "v4"] * 25
        df = pd.DataFrame({
            "empty" : pd.Series([None] * 100, dtype=object),
            # unrelated to the pair, otherwise the columns become a linked group
            "flag"  : ["x"] * 4 + ["y"] * 4 + ["x"] * 4 + ["y"] * 4 + ["x"] * 84,
            "other" : ["p", "q", "r"] * 33 + ["p"],
            # the longer values make "label" the parent of the pair
            "label" : ["long-" + c for c in codes],
            "code"  : codes,
            "num"   : range(1, 101),
        })

        def cross_join(yml):
            for col in ["empty", "flag", "other", "label"]:
                yml = self._set_column_key(
                    yml, col, "cross_join_all_unique_values", "true")
            return yml

        result = self._generate(df, edit=cross_join)

        self.assertTrue(result["empty"].isna().all())

        combinations = result[["flag", "other", "label", "code"]].drop_duplicates()
        self.assertEqual(len(combinations), 2 * 3 * 4)

        # paired columns follow their parent in the cross join
        self.assertTrue((result["code"] == result["label"].str.replace("long-", "")).all())

    def test_cross_joining_every_column_keeps_the_number_of_rows(self):
        """
        With every categorical column cross-joined there is no other column to
        provide the core rows, but each combination still appears once per core row,
        same as when some columns are not cross-joined, so the data keeps the
        number of rows asked for in the spec.
        """

        df = pd.DataFrame({
            "flag"  : ["x", "y"] * 50,
            "other" : ["p", "q", "r", "s", "t"] * 20,
            "num"   : range(1, 101),
        })

        def cross_join(yml):
            for col in ["flag", "other"]:
                yml = self._set_column_key(
                    yml, col, "cross_join_all_unique_values", "true")
            return yml

        result = self._generate(df, edit=cross_join)

        # 10 combinations with 10 core rows each
        self.assertEqual(len(result), 100)
        self.assertTrue(
            (result.groupby(["flag", "other"], observed=True).size() == 10).all())

    def test_linked_columns_keep_the_source_combinations(self):
        """
        Linked columns only ever appear in combinations found in the source data, if
        they use random values, or in the DB set, if they draw values from one, either
        in the table.column notation (mountains.range) or with the table name only.
        Paired columns follow their parent throughout.
        """

        codes = ["v1", "v2", "v3", "v4"] * 25
        df = pd.DataFrame({
            "board" : ["A", "A", "B", "B"] * 25,
            # the longer values make "label" the parent of the pair
            "label" : ["long-" + c for c in codes],
            "code"  : codes,
            "num"   : range(1, 101),
        })

        def dotted_sets(yml):
            yml = self._set_column_key(yml, "board", "anonymising_set", "mountains.range")
            return self._set_column_key(yml, "label", "anonymising_set", "mountains.peak")

        mountains = query_exhibit_database("mountains")
        db_pairs = set(zip(mountains["range"], mountains["peak"]))
        source_pairs = set(zip(df["board"], df["label"]))

        cases = {
            "random" : ({}, source_pairs),
            "dotted" : ({"edit": dotted_sets}, db_pairs),
        }

        for name, (kwargs, valid_pairs) in cases.items():
            with self.subTest(name):
                result = self._generate(df, **kwargs)

                self.assertTrue(
                    set(zip(result["board"], result["label"])).issubset(valid_pairs))
                self.assertEqual(
                    result.groupby("label", observed=True)["code"].nunique().max(), 1)

    def test_db_set_column_over_inline_limit_uses_saved_probabilities(self):
        """
        The user switches a column with saved probabilities to a DB set by editing
        the YAML. The values come from the set, in the source proportions.
        """

        df = pd.DataFrame({"cat" : ["a"] * 80 + ["b"] * 10 + ["c"] * 10})

        result = self._generate(
            df, anon_set="mountains.peak", inline_limit=2, save_probabilities={"cat"})

        mountains = query_exhibit_database("mountains")
        shares = result["cat"].astype(str).value_counts(normalize=True)

        self.assertEqual(len(shares), 3)
        self.assertTrue(set(shares.index) <= set(mountains["peak"]))
        self.assertGreater(shares.iloc[0], 0.6)

    def test_lowering_uniques_of_a_random_column(self):
        """
        Only the first values are used, however the column is generated
        """

        df = pd.DataFrame({"cat" : ["a", "b", "c", "d"] * 25, "num" : range(100)})

        cases = [
            # description, inline_limit, cross_join_all_unique_values
            ("values in the spec",      50, "false"),
            ("values in the DB",         2, "false"),
            ("all values cross-joined", 50, "true"),
        ]

        for description, limit, cross_join in cases:
            with self.subTest(description):

                def lower_uniques(yml, cross_join=cross_join):
                    yml = self._set_column_key(yml, "cat", "uniques", 2)
                    return self._set_column_key(
                        yml, "cat", "cross_join_all_unique_values", cross_join)

                result = self._generate(df, inline_limit=limit, edit=lower_uniques)

                self.assertListEqual(sorted(result["cat"].unique()), ["a", "b"])

    def test_lowering_uniques_in_linked_random_columns(self):
        """
        Fewer values are kept, every kept board still has at least one site and
        the hierarchy stays valid, whichever scenario generates the data.
        """

        sites = ["X0", "X1", "X2"] * 30 + ["Y0"] * 10
        df = pd.DataFrame({"board" : [x[0] for x in sites], "site" : sites})

        cases = [
            # board uniques, site uniques, sites expected in the output
            (2, 3, ["X0", "X1", "Y0"]),
            (2, 2, ["X0", "Y0"]),
            (1, 3, ["X0", "X1", "X2"]),
            (1, 2, ["X0", "X1"]),
        ]

        # both columns listed in the spec, site over the limit, both over it
        for limit in [50, 3, 1]:
            for boards, n_sites, expected in cases:
                with self.subTest(inline_limit=limit, board=boards, site=n_sites):

                    def lower(yml, boards=boards, n_sites=n_sites):
                        yml = self._set_column_key(yml, "board", "uniques", boards)
                        return self._set_column_key(yml, "site", "uniques", n_sites)

                    result = self._generate(df, inline_limit=limit, edit=lower)

                    self.assertListEqual(sorted(result["site"].unique()), expected)
                    self.assertTrue(
                        (result["board"] == result["site"].str[0]).all())

    def test_lowering_uniques_keeps_renamed_linked_values(self):
        """
        Rows of original_values stand for source values by position, so new names
        and their probabilities must stay with the values they replaced.
        """

        sites = ["X0", "X1", "X2"] * 30 + ["Y0"] * 10
        df = pd.DataFrame({"board" : [x[0] for x in sites], "site" : sites})

        def rename_and_lower(yml):
            for old, new in [("X0", "Ash"), ("Y0", "Dune")]:
                yml = yml.replace(f"- {old} ", f"- {new} ")
            return self._set_column_key(yml, "site", "uniques", 2)

        result = self._generate(df, edit=rename_and_lower)

        self.assertSetEqual(
            set(zip(result["board"], result["site"])), {("X", "Ash"), ("Y", "Dune")})
        # the source has three rows of X0 for every row of Y0
        self.assertGreater((result["site"] == "Ash").mean(), 0.6)

    def test_adding_or_deleting_rows_of_linked_random_columns_raises(self):
        """
        Rows of original_values are matched to the source values in the DB by
        position, so their number must stay the same.
        """

        sites = ["X0", "X1", "X2"] * 30 + ["Y0"] * 10
        df = pd.DataFrame({"board" : [x[0] for x in sites], "site" : sites})

        def delete(yml, *values):
            for value in values:
                yml = re.sub(rf"\n    - {value} +\|[^\n]*", "", yml)
            return yml

        def add_row(yml):
            return re.sub(r"(\n    - Y0 +\|[^\n]*)", r"\1\1", yml)

        cases = [
            ("delete a board", "board",
                lambda x: self._set_column_key(delete(x, "Y"), "board", "uniques", 1)),
            ("delete sites", "site",
                lambda x: self._set_column_key(
                    delete(x, "X1", "X2"), "site", "uniques", 2)),
            ("add a site", "site", add_row),
        ]

        for description, column, edit in cases:
            with self.subTest(description):
                with self.assertRaisesRegex(
                        ValueError, f"original_values of {column} must list"):
                    self._generate(df, edit=edit)

    def test_uniques_that_linked_random_columns_cannot_meet_raise(self):
        """
        Board X only has three sites and two boards need at least two sites.
        """

        sites = ["X0", "X1", "X2"] * 30 + ["Y0"] * 10
        df = pd.DataFrame({"board" : [x[0] for x in sites], "site" : sites})

        for limit in [50, 3, 1]:
            for boards, n_sites in [(1, 4), (2, 1)]:
                with self.subTest(inline_limit=limit, board=boards, site=n_sites):

                    def lower(yml, boards=boards, n_sites=n_sites):
                        yml = self._set_column_key(yml, "board", "uniques", boards)
                        return self._set_column_key(yml, "site", "uniques", n_sites)

                    with self.assertRaisesRegex(ValueError, "unique values for site"):
                        self._generate(df, inline_limit=limit, edit=lower)

    def test_lowering_uniques_of_a_random_column_warns(self):
        """
        The same for columns listed in the spec and those over the inline_limit
        """

        df = pd.DataFrame({"cat" : ["a", "b", "c", "d"] * 25})

        for limit in [50, 2]:
            with self.subTest(inline_limit=limit):
                with self.assertWarnsRegex(UserWarning, "only the first 2 are used"):
                    self._generate(
                        df, inline_limit=limit,
                        edit=lambda yml: self._set_column_key(yml, "cat", "uniques", 2))

if __name__ == "__main__" and __package__ is None:
    #overwrite __package__ builtin as per PEP 366
    __package__ = "exhibit"
    unittest.main(warnings="ignore")
