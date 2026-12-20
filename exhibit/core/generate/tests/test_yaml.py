"""
Test the YAML part of the generation routine
"""

# Standard library imports
import re
import tempfile
import unittest
from pathlib import Path

# External library imports
import pandas as pd
import yaml

# Exhibit imports
from exhibit.core.exhibit import Exhibit
from exhibit.core.spec import ExhibitSpec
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

    def _generate(self, df, anon_set=None, null_col=None, inline_limit=50, edit=None):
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
                inline_limit=inline_limit)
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

if __name__ == "__main__" and __package__ is None:
    #overwrite __package__ builtin as per PEP 366
    __package__ = "exhibit"
    unittest.main(warnings="ignore")
