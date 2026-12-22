"""
Unit and reference tests for the dict-like specification classes in spec.py:
ExhibitSpec and its sections (Metadata, Constraints, ColumnRegistry) and the column
classes (UUIDColumn, CategoricalColumn, ChildCategoricalColumn, NumericalColumn,
DateColumn).
"""

# Standard library imports
import gc
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

# External library imports
import numpy as np
import pandas as pd
import yaml
from pandas.testing import assert_frame_equal

# Module under test
from exhibit.core import spec as tm

# Exhibit imports
from exhibit.core.constants import (
    MISSING_DATA_STR,
    ORIGINAL_VALUES_DB,
    ORIGINAL_VALUES_FUNCTION,
    ORIGINAL_VALUES_PAIRED,
    ORIGINAL_VALUES_REGEX,
    ORIGINAL_VALUES_SQL,
)
from exhibit.core.sql import create_temp_table, query_exhibit_database
from exhibit.core.utils import package_dir
from exhibit.db import db_util


class TestMappingBehaviour(unittest.TestCase):
    """
    BaseMapping / SectionMapping behaviour shared by ExhibitSpec, its sections and
    the columns. ExhibitSpec, Metadata, Constraints and a few throwaway classes
    are used to exercise it.
    """

    # REDO: tests that overrides are disallowed
    def test_key_property_setters_go_through_validation(self):
        """
        Dot assignment is the same as bracket assignment, validation included
        """

        espec = tm.ExhibitSpec()

        espec.constraints.allow_duplicates = True
        self.assertIs(espec.constraints["allow_duplicates"], True)

        with self.assertRaises(TypeError):
            espec.constraints.allow_duplicates = "yes"

    def test_unsupported_key_read_warns_and_raises_key_error(self):
        """
        Unsupported keys are never silently ignored
        """

        espec = tm.ExhibitSpec()

        with (
            self.assertWarnsRegex(
                UserWarning, "'bogus' is not a supported ExhibitSpec key"
            ),
            self.assertRaises(KeyError),
        ):
            espec["bogus"]

    def test_attribute_assignment_works_on_any_private_names(self):
        """
        Only private attributes are allowed. Attributes not in _ALLOWED_KEYS raise.
        """

        espec = tm.ExhibitSpec()

        espec._scratch = 1
        self.assertEqual(espec._scratch, 1)

        with self.assertRaises(AttributeError):
            espec.typo = 1

    def test_keys_cannot_be_deleted_from_fixed_schemas(self):
        """
        Only the ColumnRegistry (open-ended keys) supports del
        """

        espec = tm.ExhibitSpec()

        for obj in (espec, espec.metadata, espec.constraints):
            with self.subTest(cls=type(obj).__name__):
                with self.assertRaises(TypeError):
                    del obj[next(iter(obj))]

    def test_update_requires_a_mapping(self):
        '''
        MutableMapping.update would try to unpack a str into pairs
        '''

        constraints = tm.Constraints()

        for bad in ("ab", [("allow_duplicates", True)], 5):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    constraints.update(bad)

    def test_update_accepts_mapping_and_keywords(self):
        """
        Standard update() call styles still work
        """

        constraints = tm.Constraints()

        constraints.update({"allow_duplicates": True})
        self.assertIs(constraints.allow_duplicates, True)

        constraints.update(allow_duplicates=False, basic_constraints=["a > b"])
        self.assertIs(constraints.allow_duplicates, False)
        self.assertEqual(constraints.basic_constraints, ["a > b"])

        constraints.update()
        self.assertEqual(constraints.basic_constraints, ["a > b"])

    def test_iteration_length_and_containment_include_derived_keys(self):
        """
        Derived keys live outside _attrs but are still part of the mapping
        """

        meta = tm.Metadata(tm.ExhibitSpec())
        meta_dict = meta.to_dict()

        for derived_key in meta._DERIVED_KEYS:
            self.assertIn(derived_key, meta_dict.keys())

    def test_repr_shows_class_and_contents(self):
        """
        All parts of the spec print consistently as ClassName({...})
        """

        self.assertEqual(
            repr(tm.Constraints()),
            "Constraints({'allow_duplicates': False, "
            "'basic_constraints': [], 'custom_constraints': {}})",
        )
        self.assertTrue(
            repr(tm.ExhibitSpec()).startswith("ExhibitSpec({'metadata': Metadata({")
        )

    def test_default_to_dict_is_a_plain_shallow_copy(self):
        """
        Sections without special export logic just return dict(self)
        """

        constraints = tm.Constraints(basic_constraints=["a > b"])
        out = constraints.to_dict()

        self.assertIs(type(out), dict)
        self.assertEqual(out, dict(constraints))

        out["allow_duplicates"] = True
        self.assertIs(constraints.allow_duplicates, False)

    def test_setting_a_derived_key_warns_and_is_skipped(self):
        """
        Keys included in section attribute _DERIVED_KEYS can't be set directly
        and are computed on each read via _compute_derived() function.
        """

        meta = tm.Metadata(tm.ExhibitSpec())

        with self.assertWarnsRegex(UserWarning, "'uuid_columns' is derived"):
            meta["uuid_columns"] = ["x"]

        self.assertEqual(meta["uuid_columns"], [])

    def test_derived_keys_need_a_compute_method(self):
        """
        A class declaring _DERIVED_KEYS must implement _compute_derived; the base
        class fails loudly at first read rather than returning something useless.
        """

        class Lazy(tm.BaseMapping):
            _ALLOWED_KEYS = ("a",)
            _DERIVED_KEYS = ("a",)

        with self.assertRaisesRegex(NotImplementedError, "_compute_derived"):
            Lazy()["a"]

    def test_reassigning_a_section_updates_it_in_place(self):
        """
        espec["metadata"] = {...} merges into the existing Metadata instead of swapping
        the object, so other references to the section stay valid.
        """

        espec = tm.ExhibitSpec()
        meta = espec.metadata

        espec["metadata"] = {"number_of_rows": 5}
        espec.metadata = {"random_seed": 9}

        self.assertIs(espec.metadata, meta)
        self.assertEqual(meta.number_of_rows, 5)
        self.assertEqual(meta.random_seed, 9)
        self.assertEqual(meta.inline_limit, 30)  # default when created

    def test_reassigning_a_section_validates_the_new_values(self):
        """
        In-place update goes through the section's own validation
        """

        espec = tm.ExhibitSpec()

        with self.assertRaises(TypeError):
            espec["constraints"] = {"allow_duplicates": "no"}

        espec["constraints"] = {"allow_duplicates": True}
        self.assertIs(espec.constraints.allow_duplicates, True)

    def test_reassigning_columns_replaces_rather_than_merges(self):
        """
        ColumnRegistry sets _clear_before_update, so the new set of columns is
        the whole set; the registry object itself stays the same.
        """

        espec = tm.ExhibitSpec()
        registry = espec.columns
        old, new = tm.DateColumn(name="old"), tm.DateColumn(name="new")

        espec.add_column(old)
        espec["columns"] = {"new": new}

        self.assertIs(espec.columns, registry)
        self.assertEqual(list(registry), ["new"])
        self.assertIsNone(old._espec)
        self.assertIs(new._espec, espec)

    def test_non_section_keys_are_replaced_on_assignment(self):
        """
        Lists and dicts are values, not sections
        """

        espec = tm.ExhibitSpec()
        espec.linked_columns = [(1, ["a", "b"])]
        espec.linked_columns = []

        self.assertEqual(espec.linked_columns, [])

    def test_equality_with_non_mappings_is_false(self):
        """
        __eq__ returns NotImplemented so Python falls back to identity
        """

        espec = tm.ExhibitSpec()

        self.assertFalse(espec == 5)
        self.assertTrue(espec != "spec")
        self.assertFalse(espec == [("metadata", 1)])

    def test_equality_handles_values_that_break_plain_comparison(self):
        """
        _values_equal exists because plain == raises on DataFrames and is wrong for NaN.
        models is a free-form dict so it's a convenient place to put awkward values.
        """

        def same(a, b):
            left, right = tm.ExhibitSpec(), tm.ExhibitSpec()
            left.models, right.models = {"m": a}, {"m": b}
            return left == right

        frame = lambda v: pd.DataFrame({"a": [v, 2]})

        cases = [
            ("nan floats", float("nan"), float("nan"), True),
            ("nan numpy and python", np.float64("nan"), float("nan"), True),
            ("different floats", 0.1 + 0.2, 0.3, False),
            ("series with nan", pd.Series([1, np.nan]), pd.Series([1, np.nan]), True),
            ("series differ", pd.Series([1, 2]), pd.Series([1, 3]), False),
            ("frames equal", frame(1), frame(1), True),
            ("frames with nan", frame(np.nan), frame(np.nan), True),
            ("frames differ", frame(1), frame(3), False),
            ("frame vs int", frame(1), 1, False),
            ("int vs array", 1, np.array([1]), False),
            ("arrays equal", np.array([1, 2]), np.array([1, 2]), True),
            ("arrays differ", np.array([1, 2]), np.array([1, 3]), False),
            ("arrays of other shape", np.array([1, 2]), np.array([1, 2, 3]), False),
            ("list vs tuple", [1], (1,), False),
            ("lists of different len", [1], [1, 1], False),
            ("lists nested nan", [1, [np.nan]], [1, [np.nan]], True),
            ("tuples", (1, 2), (1, 2), True),
            ("dict order ignored", {"a": 1, "b": 2}, {"b": 2, "a": 1}, True),
            ("dict keys differ", {"a": 1}, {"a": 1, "b": 2}, False),
            ("dict holding frames", {"x": frame(1)}, {"x": frame(1)}, True),
            ("strings", "a", "a", True),
        ]

        for label, a, b, expected in cases:
            with self.subTest(label):
                self.assertIs(same(a, b), expected)


class TestMetadata(unittest.TestCase):
    """
    Metadata section: plain settings and live per-type column lists
    """

    def test_defaults(self):
        """
        A new spec starts with a 30-category inline limit and no rows
        """

        meta = tm.ExhibitSpec().metadata

        self.assertEqual(meta.number_of_rows, 50)
        self.assertEqual(meta.inline_limit, 30)
        self.assertEqual(meta.random_seed, 0)
        self.assertEqual(meta.id, "demo")

    def test_constructor_arguments_are_used(self):
        """
        Metadata can be created standalone with its own settings
        """

        meta = tm.Metadata(tm.ExhibitSpec(), inline_limit=5, random_seed=3, id="abc")

        self.assertEqual((meta.inline_limit, meta.random_seed, meta.id), (5, 3, "abc"))

    def test_settings_are_writable(self):
        """
        Everything except the derived keys can be changed after creation
        """

        meta = tm.ExhibitSpec().metadata

        meta.number_of_rows = 10
        meta["id"] = "xyz"

        self.assertEqual((meta.number_of_rows, meta.id), (10, "xyz"))

    def test_derived_lists_follow_the_current_columns(self):
        """
        Lists are computed on every read, grouped by column type, in column order
        """

        espec = tm.ExhibitSpec()
        espec.add_column(tm.NumericalColumn(name="n1"))
        espec.add_column(tm.DateColumn(name="d1"))
        espec.add_column(tm.UUIDColumn(name="u1"))
        espec.add_column(tm.CategoricalColumn(name="c1", category_names=list("ABC")))
        espec.add_column(tm.ChildCategoricalColumn(name="c2", parent_column="c1"))
        espec.add_column(tm.NumericalColumn(name="n2"))

        meta = espec.metadata

        self.assertEqual(meta.uuid_columns, ["u1"])
        self.assertEqual(meta.categorical_columns, ["c1", "c2"])
        self.assertEqual(meta.numerical_columns, ["n1", "n2"])
        self.assertEqual(meta.date_columns, ["d1"])
        self.assertEqual(meta.geospatial_columns, [])

        del espec.columns["n1"]
        espec.add_column(tm.DateColumn(name="d2"))

        self.assertEqual(meta.numerical_columns, ["n2"])
        self.assertEqual(meta.date_columns, ["d1", "d2"])


class TestConstraints(unittest.TestCase):
    """
    Constraints section: validation on every write
    """

    def test_defaults(self):
        """
        No duplicates allowed and no constraints
        """

        constraints = tm.Constraints()

        self.assertIs(constraints.allow_duplicates, False)
        self.assertEqual(constraints.basic_constraints, [])
        self.assertEqual(constraints.custom_constraints, {})

    def test_allow_duplicates_must_be_a_real_bool(self):
        """
        Generation uses plain truthiness so the string "False" would silently mean True
        """

        for bad in ("False", 0, 1, None):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    tm.Constraints(allow_duplicates=bad)

    def test_basic_constraints_accept_every_supported_operator(self):
        """
        <, >, <=, >= and == with spaces around them; column names with spaces use tildes
        """

        good = [
            "a < b",
            "a > b",
            "a <= b",
            "a >= b",
            "a == b",
            "a > 100",
            "~col a~ > ~col b~",
            "date_col > '2018-12-01'",
            "a > -5",
        ]

        constraints = tm.Constraints(basic_constraints=good)

        self.assertEqual(constraints.basic_constraints, good)

    def test_basic_constraints_reject_malformed_items(self):
        """
        Exactly one supported operator surrounded by spaces and something on each side
        """

        for bad in ("a > b > c", "a b", "a != b", "> b", "a >", "a>b", ""):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "Basic constraint"):
                    tm.Constraints(basic_constraints=[bad])

    def test_basic_constraints_reject_wrong_types(self):
        """
        A bare string would otherwise be iterated character by character
        """

        with self.assertRaisesRegex(TypeError, "must be a list"):
            tm.Constraints(basic_constraints="a > b")

        with self.assertRaisesRegex(TypeError, "items must be str"):
            tm.Constraints(basic_constraints=["a > b", 5])

    def test_custom_constraints_accept_every_documented_action(self):
        """
        Whole list in _ALLOWED_ACTIONS is accepted
        """

        for action in tm.Constraints._ALLOWED_ACTIONS:
            with self.subTest(action=action):
                constraints = tm.Constraints(
                    custom_constraints={"c": {"targets": {"col": action}}}
                )
                self.assertEqual(
                    constraints.custom_constraints["c"]["targets"], {"col": action}
                )

    def test_custom_constraint_with_all_optional_parts(self):
        """
        filter and partition are strings (partition is comma-separated)
        """

        full = {
            "c": {
                "filter": "(a > 1)",
                "partition": "x, y",
                "targets": {"a": "make_null"},
            }
        }

        self.assertEqual(
            tm.Constraints(custom_constraints=full).custom_constraints, full
        )

    def test_custom_constraints_reject_bad_input(self):
        """
        Each rule gets its own error so that users see what to fix
        """

        good_targets = {"a": "make_null"}

        cases = [
            ("not a mapping", [1], TypeError, "must be a dict"),
            (
                "name not str",
                {1: {"targets": good_targets}},
                TypeError,
                "names must be str",
            ),
            ("value not dict", {"x": 1}, TypeError, "must be a dict"),
            (
                "unknown key",
                {"x": {"foo": 1, "targets": good_targets}},
                ValueError,
                "unsupported keys",
            ),
            (
                "filter not str",
                {"x": {"filter": 1, "targets": good_targets}},
                TypeError,
                "filter must be a str",
            ),
            (
                "partition list",
                {"x": {"partition": ["a"], "targets": good_targets}},
                TypeError,
                "partition must be a str",
            ),
            (
                "no targets",
                {"x": {"filter": "a > 1"}},
                ValueError,
                "non-empty 'targets'",
            ),
            (
                "empty targets",
                {"x": {"targets": {}}},
                ValueError,
                "non-empty 'targets'",
            ),
            (
                "targets a list",
                {"x": {"targets": ["a"]}},
                ValueError,
                "non-empty 'targets'",
            ),
            (
                "unknown action",
                {"x": {"targets": {"a": "explode"}}},
                ValueError,
                "unsupported action",
            ),
        ]

        for label, value, error, message in cases:
            with self.subTest(label):
               with self.assertRaisesRegex(error, message):
                    tm.Constraints(custom_constraints=value)

    def test_unsupported_key_is_rejected(self):
        """
        Falls through to the shared unsupported-key handling
        """

        with self.assertWarns(UserWarning), self.assertRaises(KeyError):
                tm.Constraints()["bogus"] = 1

    def test_unexpected_constructor_keywords_are_rejected_by_every_column(self):
        '''
        Spelled-out spec keys are aliases; anything else is a typo
        '''

        for cls, kwargs in [
            (tm.UUIDColumn, {}), (tm.CategoricalColumn, {"category_names": ["a"]}),
            (tm.ChildCategoricalColumn, {"parent_column": "p"}), (tm.NumericalColumn, {}),
            (tm.DateColumn, {})]:

            with self.subTest(cls=cls.__name__):
                with self.assertRaisesRegex(TypeError, r"unexpected keyword arguments: \['typo'\]"):
                    cls(name="x", typo=1, **kwargs)

class TestColumnRegistry(unittest.TestCase):
    """
    The open-ended mapping of column name -> column
    """

    def setUp(self):
        """
        A fresh spec for every test
        """

        self.espec = tm.ExhibitSpec()

    def test_add_column_registers_under_the_columns_own_name(self):
        """
        The only supported way to add: there is no key to get wrong
        """

        col = tm.DateColumn(name="when")
        self.espec.add_column(col)

        self.assertIs(self.espec.columns["when"], col)
        self.assertIs(col._espec, self.espec)

    def test_add_column_rejects_non_columns(self):
        """
        Dicts and the like are not columns
        """

        for bad in ({"name": "x"}, "x", None):
            with self.subTest(bad=bad):
               with self.assertRaisesRegex(TypeError, "Expected BaseColumn"):
                    self.espec.add_column(bad)

    def test_item_assignment_checks_type_key_and_name(self):
        """
        Bracket assignment is stricter than add_column because the key can be wrong
        """

        registry = self.espec.columns
        col = tm.DateColumn(name="when")

        with self.assertRaisesRegex(TypeError, "Expected BaseColumn"):
            registry["when"] = "not a column"

        with self.assertRaisesRegex(TypeError, "Column names must be str"):
            registry[1] = col

        with self.assertRaisesRegex(ValueError, "does not match the key"):
            registry["other"] = col

        self.assertEqual(len(registry), 0)
        self.assertIsNone(col._espec)

        registry["when"] = col
        self.assertIs(registry["when"], col)

    def test_dot_access_is_unsupported(self):
        """
        Column names are free-form so attributes could never work reliably
        """

        col = tm.DateColumn(name="when")
        self.espec.add_column(col)

        with self.assertRaises(AttributeError):
            _ = self.espec.columns.when

        with self.assertRaises(AttributeError):
            self.espec.columns.when = col

    def test_column_can_only_belong_to_one_spec(self):
        """
        Registering a column that is already attached elsewhere is refused
        """

        col = tm.DateColumn(name="when")
        self.espec.add_column(col)

        other = tm.ExhibitSpec()
        with self.assertRaisesRegex(ValueError, "already attached"):
            other.add_column(col)

        self.assertEqual(len(other.columns), 0)
        self.assertIs(col._espec, self.espec)

    def test_replacing_a_column_detaches_the_old_one(self):
        """
        Registering under an existing name replaces it
        """

        old, new = tm.DateColumn(name="when"), tm.DateColumn(name="when", uniques=3)
        self.espec.add_column(old)
        self.espec.add_column(new)

        self.assertIs(self.espec.columns["when"], new)
        self.assertIsNone(old._espec)
        self.assertIs(new._espec, self.espec)

    def test_deleting_a_column_detaches_it(self):
        """
        Detached columns can be attached again, to this or another spec
        """

        col = tm.DateColumn(name="when")
        self.espec.add_column(col)
        del self.espec.columns["when"]

        self.assertNotIn("when", self.espec.columns)
        self.assertIsNone(col._espec)

    def test_whole_registry_assignment_swaps_columns_and_attachments(self):
        """
        Outgoing columns are detached, incoming ones attached, a kept column stays attached
        """

        keep, drop, add = (tm.DateColumn(name=n) for n in ("keep", "drop", "add"))
        self.espec.add_column(keep)
        self.espec.add_column(drop)

        self.espec["columns"] = {"keep": keep, "add": add}

        self.assertEqual(list(self.espec.columns), ["keep", "add"])
        self.assertIs(keep._espec, self.espec)
        self.assertIs(add._espec, self.espec)
        self.assertIsNone(drop._espec)

    def test_whole_registry_assignment_requires_a_mapping(self):
        """
        dict() would quietly accept a list of pairs, so it's checked explicitly
        """

        col = tm.DateColumn(name="when")
        self.espec.add_column(col)

        with self.assertRaisesRegex(TypeError, "dict-like mapping"):
            self.espec["columns"] = [("when", col)]

        self.assertEqual(list(self.espec.columns), ["when"])

    def test_failed_whole_registry_assignment_rolls_back(self):
        """
        All-or-nothing: previous columns come back, attached; nothing from the failed
        batch stays attached.
        """

        before = tm.DateColumn(name="before")
        good = tm.DateColumn(name="good")
        wrong = tm.DateColumn(name="actual")
        self.espec.add_column(before)

        with self.assertRaisesRegex(ValueError, "does not match the key"):
            self.espec["columns"] = {"good": good, "expected": wrong}

        self.assertEqual(list(self.espec.columns), ["before"])
        self.assertIs(self.espec.columns["before"], before)
        self.assertIs(before._espec, self.espec)
        self.assertIsNone(good._espec)
        self.assertIsNone(wrong._espec)

    def test_rollback_when_incoming_column_belongs_to_another_spec(self):
        """
        Same all-or-nothing rule when the problem is ownership rather than naming
        """

        mine = tm.DateColumn(name="mine")
        self.espec.add_column(mine)

        other = tm.ExhibitSpec()
        theirs = tm.DateColumn(name="theirs")
        other.add_column(theirs)

        with self.assertRaisesRegex(ValueError, "already attached"):
            self.espec["columns"] = {"theirs": theirs}

        self.assertEqual(list(self.espec.columns), ["mine"])
        self.assertIs(mine._espec, self.espec)
        self.assertIs(theirs._espec, other)

    def test_registry_has_no_fixed_keys_and_no_key_properties(self):
        """
        _ALLOWED_KEYS stays empty - any name goes
        """

        self.assertEqual(tm.ColumnRegistry._ALLOWED_KEYS, ())
        self.assertEqual(tm.ColumnRegistry._DERIVED_KEYS, ())


class TestBaseColumn(unittest.TestCase):
    """
    Rules enforced on every column class
    """

    def tearDown(self):
        """
        Classes defined in tests stay in BaseColumn.__subclasses__() until collected
        """

        gc.collect()

    def test_base_column_cannot_be_instantiated(self):
        """
        Only concrete column types make sense
        """

        with self.assertRaisesRegex(TypeError, "cannot be instantiated directly"):
            tm.BaseColumn()

    def test_subclass_must_define_a_type(self):
        """
        Checked when the class is defined, not when it's used
        """

        with self.assertRaisesRegex(TypeError, "must define a class-level `_type`"):

            class NoType(tm.BaseColumn):
                _ALLOWED_KEYS = ("name",)

    def test_subclass_type_must_be_a_column_type_member(self):
        """
        Raw strings aren't accepted, even valid ones
        """

        with self.assertRaisesRegex(TypeError, "must be a ColumnType member"):

            class StringType(tm.BaseColumn):
                _type = "date"
                _ALLOWED_KEYS = ("name",)

    def test_subclass_must_define_allowed_keys(self):
        """
        An empty schema is a mistake
        """

        with self.assertRaisesRegex(TypeError, "non-empty _ALLOWED_KEYS"):

            class NoKeys(tm.BaseColumn):
                _type = tm.ColumnType.DATE

    def test_subclass_allowed_keys_must_include_name(self):
        """
        Names are what the registry keys columns by
        """

        with self.assertRaisesRegex(TypeError, "must include 'name'"):

            class NoName(tm.BaseColumn):
                _type = tm.ColumnType.DATE
                _ALLOWED_KEYS = ("uniques",)

    def test_class_for_type_finds_the_class_for_every_spec_type(self):
        """
        Used when loading columns from a dict; CategoricalColumn wins over its child
        class because it's defined first.
        """

        expected = {
            "uuid": tm.UUIDColumn,
            "categorical": tm.CategoricalColumn,
            "continuous": tm.NumericalColumn,
            "date": tm.DateColumn,
        }

        for type_value, cls in expected.items():
            with self.subTest(type_value):
                self.assertIs(tm.BaseColumn._class_for_type(type_value), cls)

    def test_class_for_type_rejects_unknown_and_unimplemented_types(self):
        """
        "geospatial" is reserved in the enum but has no class yet
        """

        for bad in ("weird", "geospatial", "", None):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "Unknown column type"):
                    tm.BaseColumn._class_for_type(bad)

    def test_every_column_exports_exactly_its_allowed_keys_and_type(self):
        """
        dict(column) has the schema keys, plus "type"; optional keys are only
        present when set (db_column_name).
        """

        columns = [
            tm.UUIDColumn(name="u"),
            tm.NumericalColumn(name="n"),
            tm.DateColumn(name="d"),
        ]

        for col in columns:
            with self.subTest(cls=type(col).__name__):
                self.assertEqual(set(col), set(col._ALLOWED_KEYS) | {"type"})

    def test_keys_are_read_only_after_construction(self):
        """
        Setting a schema key, by bracket or dot, raises; a mid-construction column was
        unfrozen but nobody can get at it.
        """

        col = tm.DateColumn(name="when")

        self.assertTrue(col._frozen)

        with self.assertRaisesRegex(AttributeError, "read-only after construction"):
            col["uniques"] = 3

        with self.assertRaisesRegex(AttributeError, "read-only after construction"):
            col.name = "other"

        self.assertEqual(col["uniques"], 7)
        self.assertEqual(col.name, "when")

    def test_private_attributes_stay_writable_on_a_frozen_column(self):
        """
        The registry needs to set _espec after construction
        """

        col = tm.DateColumn(name="when")
        col._scratch = 1

        self.assertEqual(col._scratch, 1)


class TestUUIDColumn(unittest.TestCase):
    """
    Column of unique identifiers with a frequency distribution
    """

    def test_defaults(self):
        """
        One appearance per identifier, uuid style, no missing values
        """

        col = tm.UUIDColumn(name="id")

        self.assertEqual(col.uuid_seed, 0)
        self.assertEqual(col.miss_probability, 0)
        self.assertEqual(col.anonymising_set, "uuid")
        assert_frame_equal(
            col.frequency_distribution,
            pd.DataFrame({"frequency": [1], "probability_vector": [1]}),
        )

    def test_anonymising_set_is_validated(self):
        """
        Three styles are supported
        """

        for anon_set in ("uuid", "range", "pseudo_chi"):
            with self.subTest(anon_set):
                self.assertEqual(
                    tm.UUIDColumn(name="id", anon_set=anon_set).anonymising_set,
                    anon_set,
                )

        with self.assertRaisesRegex(ValueError, "Unrecognised anon_set"):
            tm.UUIDColumn(name="id", anon_set="guid")

    def test_spelled_out_keys_win_over_short_names(self):
        """
        So that a spec's own dict can be passed in as keyword arguments
        """

        freq = pd.DataFrame({"frequency": [3], "probability_vector": [1.0]})

        col = tm.UUIDColumn(
            name="id",
            miss_proba=0.1,
            miss_probability=0.2,
            anon_set="uuid",
            anonymising_set="range",
            freq_dist=None,
            frequency_distribution=freq,
        )

        self.assertEqual(col.miss_probability, 0.2)
        self.assertEqual(col.anonymising_set, "range")
        assert_frame_equal(col.frequency_distribution, freq)

    def test_frequency_distribution_is_copied(self):
        """
        The spec owns its data
        """

        freq = pd.DataFrame({"frequency": [1, 2], "probability_vector": [0.5, 0.5]})
        col = tm.UUIDColumn(name="id", freq_dist=freq)

        freq.loc[0, "frequency"] = 99

        self.assertEqual(col.frequency_distribution["frequency"].tolist(), [1, 2])

    def test_calculate_frequency_distribution(self):
        """
        ABCDEE: four values appear once, one appears twice
        """

        result = tm.UUIDColumn.calculate_frequency_distribution(
            pd.Series(list("ABCDEE"))
        )

        self.assertEqual(list(result.columns), ["frequency", "probability_vector"])
        self.assertEqual(result["frequency"].tolist(), [1, 2])
        self.assertEqual(result["probability_vector"].tolist(), [0.8, 0.2])

    def test_from_data_infers_distribution_and_missing_rate(self):
        """
        Nulls aren't counted as an identifier but do set miss_probability
        """

        col = tm.UUIDColumn.from_data(pd.Series(["a", "b", "b", None]), name="id")

        self.assertEqual(col.name, "id")
        self.assertEqual(col.miss_probability, 0.25)
        self.assertEqual(col.frequency_distribution["frequency"].tolist(), [1, 2])
        self.assertEqual(
            col.frequency_distribution["probability_vector"].tolist(), [0.5, 0.5]
        )

    def test_from_data_accepts_plain_lists_and_blank_strings(self):
        """
        Input is normalised like all other from_data methods; whitespace-only is missing
        """

        col = tm.UUIDColumn.from_data(["a", "b", " ", ""], name="id")

        self.assertEqual(col.miss_probability, 0.5)

    def test_from_data_explicit_arguments_win_over_inferred_ones(self):
        """
        Callers know more than the data
        """

        col = tm.UUIDColumn.from_data(
            list("abc"), name="id", miss_proba=0.5, anon_set="range"
        )

        self.assertEqual(col.miss_probability, 0.5)
        self.assertEqual(col.anonymising_set, "range")

    def test_from_data_rejects_unsupported_input(self):
        """
        Delegates to the shared normaliser
        """

        with self.assertRaises(TypeError):
            tm.UUIDColumn.from_data("abc", name="id")


class TestCategoricalColumn(unittest.TestCase):
    """
    Column with a table of categories, probabilities, paired values and weights
    """

    @classmethod
    def tearDownClass(cls):
        """
        Clean up local exhibit DB from temp tables
        """

        db_util.purge_temp_tables()

    def assertTable(self, df, names, probs):
        """
        Check the category names and probabilities of an original_values DataFrame
        """

        self.assertEqual(df.iloc[:, 0].tolist(), names)
        self.assertEqual(len(df), len(probs))
        for actual, expected in zip(df["probability_vector"], probs):
            self.assertAlmostEqual(actual, expected)

    def make_cat(self, name="cat", **kwargs):
        """
        Shortcut for a plain three-category CategoricalColumn
        """
        kwargs.setdefault("category_names", ["a", "b", "c"])
        return tm.CategoricalColumn(name=name, **kwargs)

    def test_defaults(self):
        """
        Equal probabilities, a zero-probability missing row and no pairing
        """

        col = self.make_cat()

        self.assertEqual(col.name, "cat")
        self.assertEqual(col.uniques, 3)
        self.assertIs(col.cross_join_all_unique_values, False)
        self.assertEqual(col.miss_probability, 0)
        self.assertEqual(col.anonymising_set, "random")
        self.assertEqual(col.dispersion, 0)
        self.assertEqual(col.paired_columns, [])

        table = col.original_values
        self.assertEqual(list(table.columns), ["cat", "probability_vector"])
        self.assertTable(
            table, ["a", "b", "c", MISSING_DATA_STR], [1 / 3, 1 / 3, 1 / 3, 0]
        )

    def test_supplied_probabilities_are_kept(self):
        """
        Relative probabilities of real categories are never changed
        """

        col = tm.CategoricalColumn(
            name="cat", category_names=["a", "b"], category_probs=[0.75, 0.25]
        )

        self.assertTable(
            col.original_values, ["a", "b", MISSING_DATA_STR], [0.75, 0.25, 0]
        )

    def test_miss_proba_is_taken_out_of_the_real_categories(self):
        """
        Real probabilities are rescaled to leave room: with miss_proba=0.2
        the real ones add up to 0.8 but keep their ratio
        """

        col = tm.CategoricalColumn(
            name="cat",
            category_names=["a", "b"],
            category_probs=[0.75, 0.25],
            miss_proba=0.2,
        )

        self.assertEqual(col.miss_probability, 0.2)
        self.assertTable(
            col.original_values, ["a", "b", MISSING_DATA_STR], [0.6, 0.2, 0.2]
        )

    def test_explicit_missing_category_supplies_the_miss_probability(self):
        """
        miss_proba defaults to the probability given for the missing category
        """

        col = tm.CategoricalColumn(
            name="cat",
            category_names=["a", "b", MISSING_DATA_STR],
            category_probs=[0.5, 0.3, 0.2],
        )

        self.assertEqual(col.miss_probability, 0.2)
        self.assertTable(
            col.original_values, ["a", "b", MISSING_DATA_STR], [0.5, 0.3, 0.2]
        )

    def test_explicit_missing_category_without_probabilities_gets_zero(self):
        """
        No probabilities and no miss_proba: only real categories are ever drawn
        """

        col = tm.CategoricalColumn(
            name="cat", category_names=["a", "b", MISSING_DATA_STR]
        )

        self.assertEqual(col.miss_probability, 0)
        self.assertTable(
            col.original_values, ["a", "b", MISSING_DATA_STR], [0.5, 0.5, 0]
        )
        self.assertEqual(col.uniques, 2)

    def test_conflicting_miss_proba_wins_with_a_warning(self):
        """
        The constructor argument beats the probability in category_probs
        """

        with self.assertWarnsRegex(UserWarning, "miss_proba wins"):
            col = self.make_cat(
                category_names=["a", "b", MISSING_DATA_STR],
                category_probs=[0.5, 0.3, 0.2],
                miss_proba=0.1,
            )

        self.assertEqual(col.miss_probability, 0.1)
        self.assertTable(
            col.original_values, ["a", "b", MISSING_DATA_STR], [0.5625, 0.3375, 0.1]
        )

    def test_missing_category_must_come_last(self):
        """
        Position is how probabilities are matched to it
        """

        with self.assertRaisesRegex(ValueError, "must be last"):
            self.make_cat(category_names=[MISSING_DATA_STR, "a"])

    def test_invalid_arguments_are_rejected(self):
        """
        Each failure has its own message
        """

        miss = MISSING_DATA_STR
        names = ["a", "b", "c"]

        cases = [
            (
                "name not str",
                lambda: tm.CategoricalColumn(name=5, category_names=names),
                TypeError,
                "must be str",
            ),
            (
                "unknown anon_set",
                lambda: tm.CategoricalColumn(name="c", anon_set="nonsense"),
                ValueError,
                "Unrecognised anon_set",
            ),
            (
                "typo in DB table",
                lambda: tm.CategoricalColumn(name="c", anon_set="mntains.peak"),
                ValueError,
                "Unrecognised anon_set",
            ),
            (
                "typo in DB column",
                lambda: tm.CategoricalColumn(name="c", anon_set="mountains.pek"),
                ValueError,
                "Unrecognised anon_set",
            ),
            (
                "typo in bare DB table",
                lambda: tm.CategoricalColumn(name="c", anon_set="mntains"),
                ValueError,
                "Unrecognised anon_set",
            ),
            (
                "bare SELECT",
                lambda: tm.CategoricalColumn(name="c", anon_set="SELECT"),
                ValueError,
                "Unrecognised anon_set",
            ),
            (
                "no categories",
                lambda: self.make_cat(category_names=[]),
                ValueError,
                "category_names must be provided",
            ),
            (
                "probs not summing to 1",
                lambda: self.make_cat(category_probs=[0.5, 0.2, 0.1]),
                ValueError,
                "must sum to 1",
            ),
            (
                "probs too long",
                lambda: self.make_cat(category_probs=[0.5, 0.25, 0.15, 0.1]),
                ValueError,
                "category_probs has 4 items, but category_names has 3",
            ),
            (
                "paired values too short",
                lambda: self.make_cat(paired_values={"p": ["x"]}),
                ValueError,
                r"paired_values\['p'\] has 1 items",
            ),
            (
                "weights too short",
                lambda: self.make_cat(numerical_weights={"n": [1, 2]}),
                ValueError,
                r"numerical_weights\['n'\] has 2 items",
            ),
            (
                "uniques too big",
                lambda: self.make_cat(uniques=4),
                ValueError,
                r"Supplied uniques \(4\) exceeds",
            ),
            (
                "uniques doesn't count missing",
                lambda: self.make_cat(category_names=["a", "b", miss], uniques=3),
                ValueError,
                r"exceeds number of categories \(2\)",
            ),
            (
                "missing in the middle",
                lambda: self.make_cat(category_names=["a", miss, "b"]),
                ValueError,
                "must be last",
            ),
        ]

        for label, build, error, message in cases:
            with self.subTest(label):
                with self.assertRaisesRegex(error, message):
                    build()

    def test_zero_uniques_is_rejected_unless_miss_proba_is_one(self):
        """
        Uniques of zero suggest an all-null column, but the expected way to create
        all-null columns is via derived columns because miss_probability, uniques,
        category_probs all interact in complex ways.
        """

        with self.assertRaises(ValueError):
            self.make_cat(uniques=0)

        test_col = self.make_cat(uniques=0, miss_proba=1)
        self.assertTable(
            test_col.original_values, ["a", "b", "c", MISSING_DATA_STR], [0, 0, 0, 1]
        )

    def test_empty_regex_pattern_is_rejected(self):
        """
        Empty regex pattern means no values can be generated.
        """

        with self.assertRaises(ValueError):
            tm.CategoricalColumn(name="cat", anon_set="regex=")

    def test_uniques_defaults_to_real_category_count(self):
        """
        The missing placeholder never counts, and non-random columns default to 1
        """

        self.assertEqual(self.make_cat().uniques, 3)
        self.assertEqual(
            self.make_cat(category_names=["a", "b", MISSING_DATA_STR]).uniques, 2
        )
        self.assertEqual(self.make_cat(uniques=2).uniques, 2)
        self.assertEqual(tm.CategoricalColumn(name="c", anon_set="regex=a").uniques, 1)

    def test_each_anonymising_set_gets_its_own_original_values_marker(self):
        """
        Only random columns have a table; the rest point to where values come from
        """

        cases = [
            ("regex=HB[0-9]{5}", ORIGINAL_VALUES_REGEX),
            ("SELECT a FROM b", ORIGINAL_VALUES_SQL),
            ("  select  a from b", ORIGINAL_VALUES_SQL),
            ("mountains.peak", f"{ORIGINAL_VALUES_DB}: mountains"),
            ("mountains", f"{ORIGINAL_VALUES_DB}: mountains"),
            (lambda x: x, ORIGINAL_VALUES_FUNCTION),
        ]

        for anon_set, marker in cases:
            with self.subTest(anon_set=anon_set):
                col = tm.CategoricalColumn(name="cat", anon_set=anon_set)
                self.assertEqual(col.original_values, marker)
                self.assertEqual(col.anonymising_set, anon_set)

    def test_regex_pattern_property(self):
        """
        The pattern without the prefix; None for all other modes
        """

        self.assertEqual(
            tm.CategoricalColumn(name="c", anon_set="regex=HB[0-9]{5}").regex_pattern,
            "HB[0-9]{5}",
        )
        self.assertIsNone(self.make_cat().regex_pattern)
        self.assertIsNone(
            tm.CategoricalColumn(name="c", anon_set="mountains.peak").regex_pattern
        )

    def test_paired_values_add_prefixed_columns_and_paired_columns(self):
        """
        The parent holds the child values; paired_columns is just the child names
        """

        col = self.make_cat(
            paired_values={"code": ["x", "y", "z"], "other": ["1", "2", "3"]}
        )
        table = col.original_values

        self.assertEqual(col.paired_columns, ["code", "other"])
        self.assertEqual(
            list(table.columns),
            ["cat", "paired_code", "paired_other", "probability_vector"],
        )
        self.assertEqual(
            table["paired_code"].tolist(), ["x", "y", "z", MISSING_DATA_STR]
        )
        self.assertEqual(
            table["paired_other"].tolist(), ["1", "2", "3", MISSING_DATA_STR]
        )

    def test_paired_values_follow_an_explicit_missing_category(self):
        """
        If the caller supplies the missing row no extra row is appended
        """

        col = self.make_cat(
            category_names=["a", MISSING_DATA_STR],
            paired_values={"code": ["x", MISSING_DATA_STR]},
        )

        self.assertEqual(len(col.original_values), 2)

    def test_detached_column_uses_numerical_weights_as_supplied(self):
        """
        Without a spec there's nothing to reconcile against; a zero weight is added
        for the missing row.
        """

        col = self.make_cat(numerical_weights={"n": [0.5, 0.25, 0.25]})
        table = col.original_values

        self.assertEqual(col.numerical_weights, {"n": [0.5, 0.25, 0.25]})
        self.assertEqual(list(table.columns), ["cat", "probability_vector", "n"])
        self.assertEqual(table["n"].tolist(), [0.5, 0.25, 0.25, 0])

    def test_attached_column_tracks_the_specs_numerical_columns(self):
        """
        Removed numerical columns drop out, new ones get equal weights over real
        categories (zero for the missing row), supplied ones are kept.
        """

        espec = tm.ExhibitSpec()
        espec.add_column(tm.NumericalColumn(name="kept"))
        espec.add_column(tm.NumericalColumn(name="removed"))
        col = self.make_cat(
            numerical_weights={
                "kept": [0.5, 0.25, 0.25],
                "removed": [0.1, 0.2, 0.7],
                "gone": [1, 0, 0],
            }
        )
        espec.add_column(col)

        self.assertEqual(
            col.numerical_weights,
            {"kept": [0.5, 0.25, 0.25], "removed": [0.1, 0.2, 0.7]},
        )

        del espec.columns["removed"]
        espec.add_column(tm.NumericalColumn(name="added"))

        self.assertEqual(list(col.numerical_weights), ["kept", "added"])
        self.assertEqual(col.numerical_weights["added"], [1 / 3, 1 / 3, 1 / 3])

        table = col.original_values
        self.assertEqual(
            list(table.columns), ["cat", "probability_vector", "kept", "added"]
        )
        self.assertEqual(table["added"].tolist(), [1 / 3, 1 / 3, 1 / 3, 0])

    def test_equal_weights_for_new_columns_respect_an_explicit_missing_category(self):
        """
        Missing is always last and always weighted zero
        """

        espec = tm.ExhibitSpec()
        espec.add_column(tm.NumericalColumn(name="n"))
        col = self.make_cat(category_names=["a", "b", MISSING_DATA_STR])
        espec.add_column(col)

        self.assertEqual(col.numerical_weights, {"n": [0.5, 0.5, 0]})
        self.assertEqual(col.original_values["n"].tolist(), [0.5, 0.5, 0])

    def test_non_random_attached_column_has_empty_weights(self):
        """
        No categories, so nothing to weight
        """

        espec = tm.ExhibitSpec()
        espec.add_column(tm.NumericalColumn(name="n"))
        col = tm.CategoricalColumn(name="code", anon_set="regex=a")
        espec.add_column(col)

        self.assertEqual(col.numerical_weights, {"n": []})
        self.assertEqual(col.original_values, ORIGINAL_VALUES_REGEX)

    def test_inline_limit_comes_from_the_spec_when_attached(self):
        """
        Detached columns use their own, attached ones follow the live metadata value
        """

        col = self.make_cat(inline_limit=7)
        self.assertEqual(col.inline_limit, 7)

        espec = tm.ExhibitSpec()
        espec.add_column(col)
        self.assertEqual(col.inline_limit, 30)  # default

        espec.metadata.inline_limit = 4
        self.assertEqual(col.inline_limit, 4)

        del espec.columns["cat"]
        self.assertEqual(col.inline_limit, 7)

    def test_original_values_is_recomputed_on_every_read(self):
        """
        original_values is recomputed on every read, so the same column object reflects
        changes of the spec it's in.
        """

        espec = tm.ExhibitSpec()
        col = self.make_cat()
        espec.add_column(col)
        before = col.original_values

        espec.add_column(tm.NumericalColumn(name="n"))

        self.assertNotIn("n", before.columns)
        self.assertIn("n", col.original_values.columns)

    def test_to_dict_exports_every_key_with_inline_table_by_default(self):
        """
        original_values is a DataFrame when within the inline limit
        """

        col = self.make_cat(paired_values={"code": ["x", "y", "z"]})
        out = col.to_dict()

        self.assertEqual(set(out), set(col._ALLOWED_KEYS) | {"type"})
        self.assertIsInstance(out["original_values"], pd.DataFrame)
        self.assertEqual(out["paired_columns"], ["code"])
        self.assertEqual(out["type"], "categorical")

    def test_to_dict_of_non_random_column_gives_the_marker(self):
        """
        Nothing to spill into the DB
        """

        col = tm.CategoricalColumn(name="code", anon_set="regex=a")

        self.assertEqual(col.to_dict()["original_values"], ORIGINAL_VALUES_REGEX)

    def test_detached_column_never_spills_to_the_database(self):
        """
        DB table names need the spec's id so only attached columns can be written
        """

        col = self.make_cat(category_names=list("abcdef"), inline_limit=2)

        self.assertIsInstance(col.to_dict()["original_values"], pd.DataFrame)

    def test_inline_limit_boundary(self):
        """
        Exactly at the limit is still inline; one more spills. The missing category
        doesn't count.
        """

        for names, spills in [
            (list("abc"), False),
            (list("abc") + [MISSING_DATA_STR], False),
            (list("abcd"), True),
            (list("abcd") + [MISSING_DATA_STR], True),
        ]:
            with self.subTest(names=names):
                espec = tm.ExhibitSpec()
                espec.metadata.id = "v2limit"
                espec.metadata.inline_limit = 3
                espec.add_column(self.make_cat(category_names=names))

                value = espec.columns["cat"].to_dict()["original_values"]

                self.assertIsInstance(value, str if spills else pd.DataFrame)

    def test_large_columns_are_written_to_the_database(self):
        """
        Above the limit, to_dict stores the table in the Exhibit DB and returns a
        marker with the table's name; spaces in names become $ in the DB.
        """

        espec = tm.ExhibitSpec()
        espec.metadata.id = "v2spill"
        espec.metadata.inline_limit = 3
        espec.add_column(tm.NumericalColumn(name="my num"))
        col = self.make_cat(
            name="my cat",
            category_names=list("abcde"),
            paired_values={"my pair": list("vwxyz")},
        )
        espec.add_column(col)

        marker = col.to_dict()["original_values"]

        self.assertEqual(marker, f"{ORIGINAL_VALUES_DB}: temp_v2spill_my$cat")

        stored = query_exhibit_database("temp_v2spill_my$cat", distinct=False)
        assert_frame_equal(stored, col.original_values, check_dtype=False)
        self.assertEqual(
            list(stored.columns),
            ["my cat", "paired_my pair", "probability_vector", "my num"],
        )

    def test_unchanged_table_is_not_written_twice(self):
        """
        A signature of the last write avoids needless DB traffic, but any change to
        the table or the table's name triggers a new write.
        """

        espec = tm.ExhibitSpec()
        espec.metadata.id = "v2sig"
        espec.metadata.inline_limit = 3
        col = self.make_cat(category_names=list("abcde"))
        espec.add_column(col)

        with patch(
            "exhibit.core.spec.create_temp_table", wraps=create_temp_table
        ) as writer:
            col.to_dict()
            col.to_dict()
            self.assertEqual(writer.call_count, 1)

            espec.add_column(tm.NumericalColumn(name="n"))
            col.to_dict()
            self.assertEqual(writer.call_count, 2)

            espec.metadata.id = "v2sig2"
            col.to_dict()
            self.assertEqual(writer.call_count, 3)

    def test_database_table_can_be_read_back_through_from_dict(self):
        """
        Spilled columns survive a to_dict / from_dict round trip
        """

        espec = tm.ExhibitSpec()
        espec.metadata.id = "v2rt"
        espec.metadata.inline_limit = 3
        espec.add_column(
            self.make_cat(
                name="my cat",
                category_names=list("abcde"),
                category_probs=[0.5, 0.25, 0.125, 0.0625, 0.0625],
                paired_values={"my pair": list("vwxyz")},
            )
        )
        espec.add_column(
            tm.ChildCategoricalColumn(name="my pair", parent_column="my cat")
        )

        self.assertEqual(tm.ExhibitSpec.from_dict(espec.to_dict()), espec)

    # Good
    def test_db_anonymised_column_survives_a_round_trip(self):
        """
        FIXED KNOWN BUG: a column anonymised from a DB table (anon_set="mountains.peak") exports
        original_values as the bare marker "See DB table", but from_dict assumes
        every marker with that prefix is followed by ": table_name" and fails with IndexError.
        from_dict is documented as the inverse of to_dict.
        """

        espec = tm.ExhibitSpec()
        espec.add_column(tm.CategoricalColumn(name="peak", anon_set="mountains.peak"))

        with self.subTest("via dict"):
            self.assertEqual(tm.ExhibitSpec.from_dict(espec.to_dict()), espec)

        with self.subTest("via yaml"):
            loaded = tm.ExhibitSpec.from_dict(yaml.safe_load(espec.to_yaml()))
            self.assertEqual(loaded, espec)

    def test_build_probability_vectors_sorts_missing_last(self):
        """
        Order matches the sorted category names that from_data builds
        """

        series = pd.Series(["b", "a", "a", None])

        self.assertEqual(
            tm.CategoricalColumn._build_list_of_probability_vectors(series),
            [0.5, 0.25, 0.25],
        )

    def test_build_probability_vectors_can_equalise_real_categories(self):
        """
        Missing keeps its observed rate, real categories share the remainder
        """

        series = pd.Series(["a", "a", "a", "b", None, None])

        np.testing.assert_allclose(
            tm.CategoricalColumn._build_list_of_probability_vectors(series, ew=True),
            [1 / 3, 1 / 3, 1 / 3],
        )

    def test_build_probability_vectors_with_only_missing_values(self):
        """
        Nothing to equalise
        """

        self.assertEqual(
            tm.CategoricalColumn._build_list_of_probability_vectors(
                pd.Series([None, None]), ew=True
            ),
            [1.0],
        )

    def test_from_data_infers_names_probabilities_and_missing_rate(self):
        """
        Names are sorted with the missing placeholder last, whatever it'd sort as
        """

        col = tm.CategoricalColumn.from_data(
            pd.Series(["zzz", "a", "a", None], name="letters")
        )

        self.assertEqual(col.name, "letters")
        self.assertEqual(col.uniques, 2)
        self.assertEqual(col.miss_probability, 0.25)
        self.assertTable(
            col.original_values, ["a", "zzz", MISSING_DATA_STR], [0.5, 0.25, 0.25]
        )

    def test_from_data_without_nulls_has_a_zero_probability_missing_row(self):
        """
        Consistent shape for all columns
        """

        col = tm.CategoricalColumn.from_data(list("aab"), name="x")

        self.assertEqual(col.miss_probability, 0)
        self.assertTable(
            col.original_values, ["a", "b", MISSING_DATA_STR], [2 / 3, 1 / 3, 0]
        )

    def test_from_data_handles_lists_tuples_and_blank_strings(self):
        """
        Same input rules as all other from_data methods
        """

        from_tuples = tm.CategoricalColumn.from_data([("a",), ("b",)], name="x")
        self.assertTable(
            from_tuples.original_values, ["a", "b", MISSING_DATA_STR], [0.5, 0.5, 0]
        )

        blanks = tm.CategoricalColumn.from_data(["a", " ", "", "b"], name="x")
        self.assertEqual(blanks.miss_probability, 0.5)

    def test_from_data_all_null_series(self):
        """
        Only the missing category
        """

        col = tm.CategoricalColumn.from_data(pd.Series([None, None]), name="x")

        self.assertEqual(col.miss_probability, 1.0)
        self.assertEqual(col.original_values.iloc[:, 0].tolist(), [MISSING_DATA_STR])

    def test_from_data_equal_weight_option(self):
        """
        ew equalises the real categories
        """

        col = tm.CategoricalColumn.from_data(
            pd.Series(list("aaab") + [None, None]), name="x", ew=True
        )

        self.assertTable(
            col.original_values, ["a", "b", MISSING_DATA_STR], [1 / 3, 1 / 3, 1 / 3]
        )

    def test_from_data_explicit_arguments_win_over_inferred_ones(self):
        """
        Callers know more than the data (e.g. paired values and weights)
        """

        col = tm.CategoricalColumn.from_data(
            list("aab"),
            name="x",
            uniques=1,
            miss_proba=0.5,
            paired_values={"p": ["1", "2"]},
        )

        self.assertEqual(col.uniques, 1)
        self.assertEqual(col.paired_columns, ["p"])
        self.assertTable(
            col.original_values, ["a", "b", MISSING_DATA_STR], [1 / 3, 1 / 6, 0.5]
        )

    def test_from_data_rejects_unsupported_input(self):
        """
        Delegates to the shared normaliser
        """

        with self.assertRaises(TypeError):
            tm.CategoricalColumn.from_data("abc", name="x")

    def test_from_data_with_empty_input_has_nothing_to_draw_from(self):
        """
        A column with no categories is invalid in random mode
        """

        with self.assertRaisesRegex(ValueError, "category_names must be provided"):
            tm.CategoricalColumn.from_data([], name="x")

    def test_from_data_accepts_pandas_categorical_dtype_with_nulls(self):
        """
        KNOWN BUG: a pandas "category" column with missing values - common when reading
        CSVs with dtype="category" - raises TypeError ("Cannot setitem on a Categorical
        with a new category") because fillna(MISSING_DATA_STR) is called on the
        categorical itself.
        """

        series = pd.Series(list("abab") + [None], dtype="category", name="x")

        col = tm.CategoricalColumn.from_data(series)

        self.assertTable(
            col.original_values, ["a", "b", MISSING_DATA_STR], [0.4, 0.4, 0.2]
        )


class TestChildCategoricalColumn(unittest.TestCase):
    """
    Categorical column paired 1-to-1 with a parent
    """

    def test_defaults(self):
        """
        Only name, parent, miss_proba and the fixed marker
        """

        col = tm.ChildCategoricalColumn(name="code", parent_column="region")

        self.assertEqual(
            dict(col),
            {
                "type": "categorical",
                "name": "code",
                "parent_column": "region",
                "miss_probability": 0,
                "original_values": ORIGINAL_VALUES_PAIRED,
            },
        )

    def test_db_column_name_is_optional(self):
        """
        Only present when supplied
        """

        plain = tm.ChildCategoricalColumn(name="code", parent_column="region")
        aliased = tm.ChildCategoricalColumn(
            name="code", parent_column="region", db_column_name="peak"
        )

        self.assertNotIn("db_column_name", plain)
        self.assertEqual(aliased.db_column_name, "peak")

    def test_spelled_out_miss_probability_wins(self):
        """
        Same alias rule as every other column
        """

        col = tm.ChildCategoricalColumn(
            name="code", parent_column="region", miss_proba=0.1, miss_probability=0.3
        )

        self.assertEqual(col.miss_probability, 0.3)

    def test_original_values_is_always_the_paired_marker(self):
        """
        Never derived from the parent, even once attached to a spec
        """

        espec = tm.ExhibitSpec()
        col = tm.ChildCategoricalColumn(name="code", parent_column="missing parent")
        espec.add_column(col)

        self.assertEqual(col.original_values, ORIGINAL_VALUES_PAIRED)
        self.assertEqual(col.to_dict()["original_values"], ORIGINAL_VALUES_PAIRED)


class TestNumericalColumn(unittest.TestCase):
    """
    Numerical column
    """

    def test_defaults(self):
        """
        Integers drawn uniformly between 0 and 100
        """

        col = tm.NumericalColumn(name="n")

        self.assertEqual(col.precision, "integer")
        self.assertEqual(col.distribution, "weighted_uniform")
        self.assertEqual(
            col.distribution_parameters,
            {"dispersion": 0.1, "target_min": 0, "target_max": 100},
        )
        self.assertEqual(col.miss_probability, 0)

    def test_supplied_parameters_replace_the_defaults(self):
        """
        Not merged: the caller must supply every key the distribution needs
        """

        col = tm.NumericalColumn(name="n", distribution_parameters={"target_min": 5})

        self.assertEqual(col.distribution_parameters, {"target_min": 5})

    def test_spelled_out_miss_probability_wins(self):
        """
        Same alias rule as every other column
        """

        col = tm.NumericalColumn(name="n", miss_proba=0.1, miss_probability=0.2)

        self.assertEqual(col.miss_probability, 0.2)

    def test_unsupported_precision_and_distribution_are_rejected(self):
        """
        Unsupported options should fail early rather than during generation.
        """

        with self.subTest("precision"):
            with self.assertRaises(ValueError):
                tm.NumericalColumn(name="n", precision="decimal")

        with self.subTest("distribution"):
            with self.assertRaises(ValueError):
                tm.NumericalColumn(name="n", distribution="poisson")

    def test_from_data_infers_statistics_rounded_to_two_places(self):
        """
        Nulls are ignored by the statistics and counted in miss_probability
        """

        col = tm.NumericalColumn.from_data(
            pd.Series([0.123, 0.456, 0.789, None]), name="n"
        )

        self.assertEqual(col.precision, "float")
        self.assertEqual(col.miss_probability, 0.25)
        self.assertEqual(
            col.distribution_parameters,
            {
                "dispersion": 0.1,
                "target_sum": 1.37,
                "target_min": 0.12,
                "target_max": 0.79,
                "target_mean": 0.46,
                "target_std": 0.33,
            },
        )

    def test_from_data_precision_is_based_on_values_not_dtype(self):
        """
        Whole numbers stored as floats (because of nulls) are still integers
        """

        self.assertEqual(
            tm.NumericalColumn.from_data(
                pd.Series([1.0, 2.0, None]), name="n"
            ).precision,
            "integer",
        )
        self.assertEqual(
            tm.NumericalColumn.from_data([1, 2, 3], name="n").precision, "integer"
        )

    def test_from_data_rejects_booleans_and_text(self):
        """
        Booleans are numeric to numpy but belong in a CategoricalColumn
        """

        with self.assertRaisesRegex(ValueError, "does not accept boolean"):
            tm.NumericalColumn.from_data(pd.Series([True, False]), name="n")

        with self.assertRaisesRegex(ValueError, "numeric-like"):
            tm.NumericalColumn.from_data(pd.Series(["1", "2"]), name="n")

    def test_from_data_explicit_arguments_win_over_inferred_ones(self):
        """
        Callers know more than the data
        """

        col = tm.NumericalColumn.from_data(
            pd.Series([1, 2, 3]), name="n", precision="float", miss_proba=0.5
        )

        self.assertEqual(col.precision, "float")
        self.assertEqual(col.miss_probability, 0.5)


class TestDateColumn(unittest.TestCase):
    """
    Date column
    """

    def test_defaults(self):
        """
        Seven days from the start of the century, fully cross-joined
        """

        col = tm.DateColumn(name="d")

        self.assertEqual(
            dict(col),
            {
                "type": "date",
                "name": "d",
                "from_date": "2000-01-01",
                "to_date": None,
                "uniques": 7,
                "frequency": "D",
                "cross_join_all_unique_values": True,
                "miss_probability": 0,
                "anonymising_set": "random",
            },
        )

    def test_spelled_out_keys_win_over_short_names(self):
        """
        So that a spec's own dict can be passed in as keyword arguments
        """

        col = tm.DateColumn(
            name="d",
            freq="D",
            frequency="MS",
            cross_join=True,
            cross_join_all_unique_values=False,
            miss_proba=0.1,
            miss_probability=0.2,
            anon_set="random",
            anonymising_set="SELECT d FROM t",
        )

        self.assertEqual(col.frequency, "MS")
        self.assertIs(col.cross_join_all_unique_values, False)
        self.assertEqual(col.miss_probability, 0.2)
        self.assertEqual(col.anonymising_set, "SELECT d FROM t")

    def test_non_iso_start_date_is_rejected(self):
        """
        We enforce ISO format for date strings: YYYY-DD-MM.
        """

        for bad in ("foo", "01/02/2020"):
            with self.subTest(from_date=bad):
                with self.assertRaisesRegex(ValueError, "Can't parse supplied value"):
                    tm.DateColumn(name="d", from_date=bad)

    def test_from_data_rejects_plain_numbers(self):
        '''
        Numbers are "coerced" by pd.to_datetime into nanoseconds since 1970, so
        a column of 1, 2 silently becomes the date 1970-01-01.
        '''

        with self.assertRaises(TypeError):
            tm.DateColumn.from_data(pd.Series([1, 2]), name="d")

    def test_from_data_infers_range_uniques_and_missing_rate(self):
        """
        Dates are exported as ISO strings
        """

        series = pd.Series(
            pd.date_range("2020-01-01", periods=4, freq="D").append(
                pd.DatetimeIndex([pd.NaT])
            )
        )

        col = tm.DateColumn.from_data(series, name="d")

        self.assertEqual(col.from_date, "2020-01-01")
        self.assertEqual(col.to_date, "2020-01-04")
        self.assertEqual(col.uniques, 4)
        self.assertEqual(col.miss_probability, 0.2)

    def test_from_data_guesses_frequency(self):
        """
        Daily data gives "D"
        """

        series = pd.Series(pd.date_range("2020-01-01", periods=10, freq="D"))

        self.assertEqual(tm.DateColumn.from_data(series, name="d").frequency, "D")

    def test_from_data_converts_date_strings(self):
        """
        Anything pandas can parse as a date is accepted
        """

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            col = tm.DateColumn.from_data(["2020-01-01", "2020-01-03"], name="d")

        self.assertEqual(
            (col.from_date, col.to_date, col.uniques), ("2020-01-01", "2020-01-03", 2)
        )

    def test_from_data_rejects_text_that_is_not_a_date(self):
        """
        The message says what was received
        """

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with self.assertRaisesRegex(ValueError, "expects a datetime-like series"):
                tm.DateColumn.from_data(pd.Series(["foo", "bar"]), name="d")

    def test_from_data_explicit_arguments_win_over_inferred_ones(self):
        """
        Callers know more than the data
        """

        series = pd.Series(pd.date_range("2020-01-01", periods=3, freq="D"))
        col = tm.DateColumn.from_data(series, name="d", freq="MS", uniques=10)

        self.assertEqual((col.frequency, col.uniques), ("MS", 10))

    def test_from_data_handles_empty_series(self):
        """
        Constructor arguments are different if working with empty date column.
        """

        series = pd.Series([None, None, None])
        col = tm.DateColumn.from_data(series, name="d")

        self.assertEqual((col.frequency, col.uniques, col.miss_probability), ("D", 0, 1))


class TestExhibitSpec(unittest.TestCase):
    """
    The top-level specification: construction, export and the alternative constructors
    """

    @classmethod
    def tearDownClass(cls):
        """
        Clean up local exhibit DB from temp tables
        """

        db_util.purge_temp_tables()

    def _get_probas_from_seeded_db_columns(self, save_probabilities, ew=False):
        """
        Probabilities written to the DB for two long columns: "name", which is the
        parent of "code", and the unpaired "other"

        Returns a dictionary {column_name: probability_vector}
        """

        names = ["Aaaa"] * 6 + ["Bbbb"] * 3 + ["Cccc"]
        df = pd.DataFrame({
            "name"  : names,
            "code"  : [x[0] for x in names],
            "other" : ["x", "y", "z", "x", "y", "x", "x", "x", "x", "x"],
        })

        spec = tm.ExhibitSpec.from_data(
            df, inline_limit=2, id="saveprob", ew=ew,
            save_probabilities=save_probabilities)
        spec.to_dict()  # writes the DB tables

        # the last row is Missing data, which the source doesn't have
        return {
            col: query_exhibit_database(f"temp_saveprob_{col}")["probability_vector"]
                    .astype(float).round(3).tolist()[:-1]
            for col in ("name", "other")
        }

    def test_save_probabilities_for_child_column_applies_to_parent(self):
        """
        Only parent column has probabilities - child paired columns are generated based on
        the parent's values. You can specify any of the parent / child to indicate that the
        whole pair should end up with the original probabilities, not equalised as is the default.
        """

        for requested in [{"code"}, "code", "name", {"name", "code"}]:
            with self.subTest(requested=requested):
                self.assertDictEqual(
                    self._get_probas_from_seeded_db_columns(requested),
                    {"name": [0.6, 0.3, 0.1], "other": [0.333, 0.333, 0.333]})

    def test_equal_weights_applies_to_listed_column_within_inline_limit(self):
        """
        save_probabilities only applies to columns being put into DB; for columns
        that fit within inline_limit, it has no effect.
        """

        df = pd.DataFrame({"name": ["a"] * 3 + ["b"]})

        spec = tm.ExhibitSpec.from_data(df, ew=True, save_probabilities="name")
        probs = spec["columns"]["name"]["original_values"]["probability_vector"]

        self.assertListEqual(probs.tolist()[:-1], [0.5, 0.5])

    def make_full_spec(self, inline_limit=30, id="v2full"):
        """
        A spec using every column type, paired columns, numerical weights, constraints and
        linked columns. Numbers are chosen to be exactly representable in binary floating point,
        so that dict / YAML round-trips can be compared for exact equality.
        """

        espec = tm.ExhibitSpec()
        espec.metadata.number_of_rows = 100
        espec.metadata.inline_limit = inline_limit
        espec.metadata.random_seed = 7
        espec.metadata.id = id

        espec.add_column(
            tm.UUIDColumn(
                name="person_id",
                uuid_seed=3,
                anon_set="range",
                miss_proba=0.25,
                freq_dist=pd.DataFrame(
                    {"frequency": [1, 2], "probability_vector": [0.5, 0.5]}
                ),
            )
        )

        espec.add_column(
            tm.NumericalColumn(
                name="cost",
                precision="float",
                distribution="normal",
                distribution_parameters={"target_mean": 10.5, "target_std": 2.0},
                miss_proba=0.5,
            )
        )
        espec.add_column(tm.NumericalColumn(name="count"))

        espec.add_column(
            tm.DateColumn(
                name="when",
                uniques=3,
                freq="MS",
                from_date="2020-01-01",
                to_date="2020-03-01",
                cross_join=False,
                miss_proba=0.5,
            )
        )

        espec.add_column(
            tm.CategoricalColumn(
                name="region",
                category_names=["North", "South", "West"],
                category_probs=[0.5, 0.25, 0.25],
                numerical_weights={
                    "cost": [0.5, 0.25, 0.25],
                    "count": [0.25, 0.25, 0.5],
                },
                paired_values={"region code": ["N", "S", "W"]},
                uniques=2,
                dispersion=0.5,
            )
        )
        espec.add_column(
            tm.ChildCategoricalColumn(
                name="region code", parent_column="region", miss_proba=0.5
            )
        )

        espec.add_column(
            tm.CategoricalColumn(
                name="plain",
                category_names=["x", "y"],
                category_probs=[0.5, 0.5],
                miss_proba=0.5,
            )
        )
        espec.add_column(tm.CategoricalColumn(name="code", anon_set="regex=HB[0-9]{2}"))

        espec.constraints.allow_duplicates = True
        espec.constraints.basic_constraints = ["cost > count"]
        espec.constraints.custom_constraints = {
            "c1": {
                "filter": "(cost > 1)",
                "partition": "region",
                "targets": {"cost": "make_null"},
            }
        }

        espec.linked_columns = [(1, ["region", "plain"])]
        espec.derived_columns = {"ratio": "(cost / count)"}
        espec.models = {"my_model": {"alpha": 1}}

        return espec

    def test_new_spec_has_every_section_empty(self):
        """
        Sections are created in a fixed order with the right types
        """

        espec = tm.ExhibitSpec()

        self.assertEqual(
            list(espec),
            [
                "metadata",
                "columns",
                "constraints",
                "linked_columns",
                "derived_columns",
                "models",
            ],
        )
        self.assertIsInstance(espec.metadata, tm.Metadata)
        self.assertIsInstance(espec.columns, tm.ColumnRegistry)
        self.assertIsInstance(espec.constraints, tm.Constraints)
        self.assertEqual(espec.linked_columns, [])
        self.assertEqual(espec.derived_columns, {})
        self.assertEqual(espec.models, {})

    def test_sections_know_their_spec(self):
        """
        Metadata and the registry need the spec to compute derived data and attach columns
        """

        espec = tm.ExhibitSpec()

        self.assertIs(espec.metadata._espec, espec)
        self.assertIs(espec.columns._espec, espec)

    def test_spec_equality_is_value_based(self):
        """
        Two specs built the same way are equal; changing anything makes them differ
        """

        self.assertEqual(self.make_full_spec(), self.make_full_spec())

        other = self.make_full_spec()
        other.constraints.allow_duplicates = False
        self.assertNotEqual(self.make_full_spec(), other)

        other = self.make_full_spec()
        other.derived_columns = {"ratio": "(cost * count)"}
        self.assertNotEqual(self.make_full_spec(), other)

    def test_spec_equals_its_plain_dict_rendering(self):
        """
        Any Mapping can match any other, so a spec equals its own to_dict()
        """

        espec = self.make_full_spec()

        self.assertEqual(espec, espec.to_dict())
        self.assertEqual(espec.columns["region"], dict(espec.columns["region"]))
        self.assertEqual(espec.columns["region"], espec.columns["region"].to_dict())

    def test_to_dict_renders_plain_containers_in_column_order(self):
        """
        Everything is a built-in type so it can be serialised
        """

        out = self.make_full_spec().to_dict()

        self.assertIs(type(out), dict)
        self.assertEqual(
            list(out),
            [
                "metadata",
                "columns",
                "constraints",
                "linked_columns",
                "derived_columns",
                "models",
            ],
        )
        self.assertIs(type(out["metadata"]), dict)
        self.assertIs(type(out["constraints"]), dict)
        self.assertEqual(
            list(out["columns"]),
            [
                "person_id",
                "cost",
                "count",
                "when",
                "region",
                "region code",
                "plain",
                "code",
            ],
        )

        for name, attrs in out["columns"].items():
            with self.subTest(column=name):
                self.assertIs(type(attrs), dict)
                self.assertEqual(attrs["name"], name)

        self.assertEqual(out["linked_columns"], [(1, ["region", "plain"])])
        self.assertEqual(out["derived_columns"], {"ratio": "(cost / count)"})
        self.assertEqual(out["models"], {"my_model": {"alpha": 1}})

    def test_to_dict_metadata_includes_derived_lists(self):
        """
        Handy for readers of the spec even though from_dict ignores them
        """

        meta = self.make_full_spec().to_dict()["metadata"]

        self.assertEqual(meta["uuid_columns"], ["person_id"])
        self.assertEqual(meta["numerical_columns"], ["cost", "count"])
        self.assertEqual(meta["date_columns"], ["when"])
        self.assertEqual(
            meta["categorical_columns"], ["region", "region code", "plain", "code"]
        )
        self.assertEqual(meta["geospatial_columns"], [])
        self.assertEqual(
            (meta["number_of_rows"], meta["random_seed"], meta["id"]),
            (100, 7, "v2full"),
        )

    def test_to_yaml_gives_a_string_that_loads_back_to_the_same_spec(self):
        """
        Values in make_full_spec are exact in 3 decimal places so nothing is lost
        """

        espec = self.make_full_spec()
        text = espec.to_yaml()

        self.assertIsInstance(text, str)
        self.assertEqual(tm.ExhibitSpec.from_dict(yaml.safe_load(text)), espec)

    def test_to_yaml_formats_tables_as_padded_csv_like_lists(self):
        """
        Categorical tables: header, then one row per category; each row ends with " |"
        """

        loaded = yaml.safe_load(self.make_full_spec().to_yaml())["columns"]

        table = loaded["region"]["original_values"]
        header = [x.strip() for x in table[0].split("|")]

        self.assertEqual(
            header,
            ["region", "paired_region code", "probability_vector", "cost", "count", ""],
        )
        self.assertEqual(len(table), 5)
        self.assertTrue(all(row.endswith(" |") for row in table))
        self.assertEqual(
            [x.strip() for x in table[1].split("|")],
            ["North", "N", "0.500", "0.500", "0.250", ""],
        )
        self.assertEqual(
            [x.strip() for x in table[-1].split("|")][:2],
            [MISSING_DATA_STR, MISSING_DATA_STR],
        )

        self.assertEqual(
            loaded["person_id"]["frequency_distribution"],
            [
                "frequency | probability_vector",
                "1         | 0.500",
                "2         | 0.500",
            ],
        )

    def test_to_yaml_leaves_markers_as_they_are(self):
        """
        Only DataFrames are turned into tables
        """

        loaded = yaml.safe_load(self.make_full_spec().to_yaml())["columns"]

        self.assertEqual(loaded["code"]["original_values"], ORIGINAL_VALUES_REGEX)
        self.assertEqual(
            loaded["region code"]["original_values"], ORIGINAL_VALUES_PAIRED
        )

    def test_to_yaml_rounds_miss_probability_but_never_to_zero(self):
        """
        3 decimal places in the file; a tiny non-zero rate would otherwise read back as 0
        """

        espec = tm.ExhibitSpec()
        for name, proba in [
            ("tiny", 0.0004),
            ("rounded", 0.12345),
            ("zero", 0),
            ("uuid", 0),
        ]:
            col = (tm.UUIDColumn if name == "uuid" else tm.DateColumn)(
                name=name, miss_proba=proba
            )
            espec.add_column(col)

        loaded = yaml.safe_load(espec.to_yaml())["columns"]

        self.assertEqual(
            {name: col["miss_probability"] for name, col in loaded.items()},
            {"tiny": 0.001, "rounded": 0.123, "zero": 0.0, "uuid": 0.0},
        )
        self.assertTrue(
            all(isinstance(c["miss_probability"], float) for c in loaded.values())
        )

    def test_to_yaml_does_not_modify_the_spec(self):
        """
        YAML-specific formatting is applied to a copy
        """

        espec = self.make_full_spec()
        espec.to_yaml()

        self.assertEqual(espec, self.make_full_spec())

    def test_to_yaml_writes_large_columns_to_the_database(self):
        """
        The YAML keeps the marker pointing at the table, and the spec can be rebuilt from it
        """

        espec = self.make_full_spec(inline_limit=2, id="v2yaml")
        espec.add_column(
            tm.CategoricalColumn(
                name="big cat",
                category_names=list("abcd"),
                category_probs=[0.5, 0.25, 0.125, 0.125],
            )
        )

        text = yaml.safe_load(espec.to_yaml())

        self.assertEqual(
            text["columns"]["big cat"]["original_values"],
            f"{ORIGINAL_VALUES_DB}: temp_v2yaml_big$cat",
        )
        self.assertEqual(tm.ExhibitSpec.from_dict(text), espec)

    def minimal_dict(self, **overrides):
        """
        The smallest valid input for from_dict
        """

        base = {
            "metadata": {
                "number_of_rows": 10,
                "inline_limit": 20,
                "random_seed": 1,
                "id": "abc",
            },
            "columns": {},
        }
        base.update(overrides)
        return base

    def test_from_dict_minimal_spec(self):
        """
        Metadata is copied across; other sections get their defaults
        """

        espec = tm.ExhibitSpec.from_dict(self.minimal_dict())

        self.assertEqual(
            (
                espec.metadata.number_of_rows,
                espec.metadata.inline_limit,
                espec.metadata.random_seed,
                espec.metadata.id,
            ),
            (10, 20, 1, "abc"),
        )
        self.assertEqual(len(espec.columns), 0)
        self.assertIs(espec.constraints.allow_duplicates, False)
        self.assertEqual(espec.linked_columns, [])

    def test_from_dict_requires_metadata(self):
        """
        Generation can't proceed without it, so a missing or empty section is an error
        """

        with self.assertRaises(KeyError):
            tm.ExhibitSpec.from_dict({"columns": {}})

        with self.assertRaises(KeyError):
            tm.ExhibitSpec.from_dict(self.minimal_dict(metadata={}))

    def test_from_dict_ignores_derived_metadata_lists(self):
        """
        The lists are recomputed from the columns, so stale ones in the input can't matter
        """

        data = self.minimal_dict()
        data["metadata"]["date_columns"] = ["not a column"]
        data["metadata"]["numerical_columns"] = None

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            espec = tm.ExhibitSpec.from_dict(data)

        self.assertEqual(espec.metadata.date_columns, [])
        self.assertEqual(espec.metadata.numerical_columns, [])

    def test_from_dict_reports_unsupported_keys_at_every_level(self):
        """
        Hand-edited specs often have typos; they're reported, not silently dropped
        """

        data = self.minimal_dict(
            bar=1,
            foo=2,
            constraints={"typo": 1},
            columns={"x": {"type": "date", "zzz": 1}},
        )
        data["metadata"]["oops"] = 1

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            espec = tm.ExhibitSpec.from_dict(data)

        messages = sorted(
            str(w.message) for w in caught if issubclass(w.category, UserWarning)
        )
        self.assertEqual(
            messages,
            [
                "Column 'x': unsupported keys ignored: ['zzz']",
                "Constraints: unsupported keys ignored: ['typo']",
                "Metadata: unsupported keys ignored: ['oops']",
                "Specification: unsupported keys ignored: ['bar', 'foo']",
            ],
        )
        self.assertEqual(list(espec.columns), ["x"])

    def test_unsupported_key_warning_points_at_the_caller_of_from_dict(self):
        """
        Attribution of the "unsupported keys" warnings, which uses a fixed stacklevel
        """

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tm.ExhibitSpec.from_dict(self.minimal_dict(foo=1))

        self.assertEqual(len(caught), 1)
        self.assertEqual(Path(caught[0].filename).resolve(), Path(__file__).resolve())

    def test_from_dict_handles_sections_that_yaml_reads_as_none(self):
        """
        An empty "key:" line in YAML becomes None
        """

        data = self.minimal_dict(
            constraints=None, linked_columns=None, derived_columns=None, models=None
        )

        espec = tm.ExhibitSpec.from_dict(data)

        self.assertEqual(dict(espec.constraints), dict(tm.Constraints()))
        self.assertEqual(espec.linked_columns, [])
        self.assertEqual(espec.derived_columns, {})
        self.assertEqual(espec.models, {})

        data = self.minimal_dict(
            constraints={
                "allow_duplicates": True,
                "basic_constraints": None,
                "custom_constraints": None,
            }
        )
        espec = tm.ExhibitSpec.from_dict(data)

        self.assertIs(espec.constraints.allow_duplicates, True)
        self.assertEqual(espec.constraints.basic_constraints, [])
        self.assertEqual(espec.constraints.custom_constraints, {})

    def test_from_dict_populates_remaining_sections(self):
        """
        Linked columns are normalised to (number, list) pairs whatever sequence types come in
        """

        data = self.minimal_dict(
            constraints={
                "allow_duplicates": True,
                "basic_constraints": ["a > b"],
                "custom_constraints": {"c": {"targets": {"a": "make_null"}}},
            },
            linked_columns=[[1, ("a", "b")], (2, ["c", "d"])],
            derived_columns={"r": "a / b"},
            models={"m": {"x": 1}},
        )

        espec = tm.ExhibitSpec.from_dict(data)

        self.assertIs(espec.constraints.allow_duplicates, True)
        self.assertEqual(espec.constraints.basic_constraints, ["a > b"])
        self.assertEqual(
            espec.constraints.custom_constraints, {"c": {"targets": {"a": "make_null"}}}
        )
        self.assertEqual(espec.linked_columns, [(1, ["a", "b"]), (2, ["c", "d"])])
        self.assertEqual(espec.derived_columns, {"r": "a / b"})
        self.assertEqual(espec.models, {"m": {"x": 1}})

    def test_from_dict_validates_what_it_loads(self):
        """
        Sections go through the same validation as direct assignment
        """

        with self.assertRaises(ValueError):
            tm.ExhibitSpec.from_dict(
                self.minimal_dict(constraints={"basic_constraints": ["nonsense"]})
            )

    def test_from_dict_builds_each_column_type(self):
        """
        Spec keys go straight into the constructors
        """

        columns = {
            "n": {
                "type": "continuous",
                "precision": "float",
                "distribution": "normal",
                "distribution_parameters": {"target_mean": 1},
                "miss_probability": 0.1,
            },
            "d": {
                "type": "date",
                "from_date": "2020-01-01",
                "to_date": None,
                "uniques": 3,
                "frequency": "MS",
                "cross_join_all_unique_values": False,
                "miss_probability": 0.2,
                "anonymising_set": "random",
            },
            "u": {
                "type": "uuid",
                "uuid_seed": 2,
                "miss_probability": 0.3,
                "anonymising_set": "range",
                "frequency_distribution": [
                    "frequency | probability_vector",
                    "1         | 0.250",
                    "2         | 0.750",
                ],
            },
            "r": {
                "type": "categorical",
                "original_values": ORIGINAL_VALUES_REGEX,
                "anonymising_set": "regex=HB[0-9]{2}",
                "miss_probability": 0.4,
                "uniques": 1,
                "cross_join_all_unique_values": True,
                "dispersion": 0.6,
            },
        }

        espec = tm.ExhibitSpec.from_dict(self.minimal_dict(columns=columns))

        self.assertEqual(
            {n: type(c) for n, c in espec.columns.items()},
            {
                "n": tm.NumericalColumn,
                "d": tm.DateColumn,
                "u": tm.UUIDColumn,
                "r": tm.CategoricalColumn,
            },
        )
        self.assertEqual(espec.columns["n"].distribution_parameters, {"target_mean": 1})
        self.assertEqual(espec.columns["n"].miss_probability, 0.1)
        self.assertEqual(espec.columns["d"].frequency, "MS")
        self.assertIs(espec.columns["d"].cross_join_all_unique_values, False)
        self.assertEqual(espec.columns["u"].anonymising_set, "range")
        self.assertEqual(espec.columns["r"].regex_pattern, "HB[0-9]{2}")
        self.assertEqual(espec.columns["r"].dispersion, 0.6)
        self.assertIs(espec.columns["r"].cross_join_all_unique_values, True)

        freq = espec.columns["u"].frequency_distribution
        self.assertEqual(freq["frequency"].tolist(), [1, 2])
        self.assertTrue(pd.api.types.is_integer_dtype(freq["frequency"]))
        self.assertEqual(freq["probability_vector"].tolist(), [0.25, 0.75])

    def test_from_dict_rejects_unknown_column_types(self):
        """
        Including "geospatial", which is reserved but not implemented
        """

        for type_name in ("weird", "geospatial"):
            with self.subTest(type_name):
                with self.assertRaisesRegex(ValueError, "Unknown column type"):
                    tm.ExhibitSpec.from_dict(
                        self.minimal_dict(columns={"x": {"type": type_name}})
                    )

    def test_from_dict_requires_a_column_type(self):
        """
        There's no sensible default
        """

        with self.assertRaises(KeyError):
            tm.ExhibitSpec.from_dict(self.minimal_dict(columns={"x": {}}))

    def categorical_dict(self, original_values, **extra):
        """
        A spec dict with a numerical column "n" and a categorical column "c"
        """

        data = self.minimal_dict(
            columns={
                "n": {"type": "continuous"},
                "c": {
                    "type": "categorical",
                    "original_values": original_values,
                    **extra,
                },
            }
        )
        data["metadata"]["numerical_columns"] = ["n"]

        return data

    def test_from_dict_reads_original_values_tables(self):
        """
        The csv-like list becomes a DataFrame with the numerical weights for the
        numerical columns named in the metadata
        """

        espec = tm.ExhibitSpec.from_dict(
            self.categorical_dict(
                [
                    "c            | probability_vector | n     |",
                    "a            | 0.750              | 0.250 |",
                    "b            | 0.250              | 0.750 |",
                    "Missing data | 0.000              | 0.000 |",
                ]
            )
        )

        col = espec.columns["c"]

        self.assertEqual(col.numerical_weights, {"n": [0.25, 0.75, 0.0]})
        self.assertEqual(col.paired_columns, [])
        self.assertEqual(col.uniques, 2)
        self.assertEqual(col.miss_probability, 0)
        self.assertEqual(
            col.original_values.iloc[:, 0].tolist(), ["a", "b", MISSING_DATA_STR]
        )
        self.assertEqual(
            col.original_values["probability_vector"].tolist(), [0.75, 0.25, 0.0]
        )

    def test_from_dict_rescales_hand_edited_probabilities(self):
        """
        Rounded or edited tables rarely add up to 1, so they're normalised; ratios stay
        """

        espec = tm.ExhibitSpec.from_dict(
            self.categorical_dict(
                [
                    "c            | probability_vector |",
                    "a            | 0.600              |",
                    "b            | 0.400              |",
                    "Missing data | 0.200              |",
                ]
            )
        )

        col = espec.columns["c"]
        probs = col.original_values["probability_vector"]

        self.assertAlmostEqual(probs.sum(), 1.0)
        self.assertAlmostEqual(probs.iloc[0] / probs.iloc[1], 1.5)
        self.assertAlmostEqual(col.miss_probability, 0.2 / 1.2)

    def test_from_dict_takes_paired_columns_from_the_table(self):
        """
        A different paired_columns list in the spec can't take effect
        """

        espec = tm.ExhibitSpec.from_dict(
            self.categorical_dict(
                [
                    "c            | paired_d     | probability_vector |",
                    "a            | x            | 0.500              |",
                    "b            | y            | 0.500              |",
                    "Missing data | Missing data | 0.000              |",
                ],
                paired_columns=["not_in_the_table"],
            )
        )

        col = espec.columns["c"]

        self.assertEqual(col.paired_columns, ["d"])
        self.assertEqual(
            col.original_values["paired_d"].tolist(), ["x", "y", MISSING_DATA_STR]
        )

    def test_from_dict_ignores_weight_columns_not_listed_in_metadata(self):
        """
        Only numerical columns declared in the metadata are treated as weights
        """

        espec = tm.ExhibitSpec.from_dict(
            self.categorical_dict(
                [
                    "c            | probability_vector | n     | stale |",
                    "a            | 0.500              | 0.500 | 0.1   |",
                    "b            | 0.500              | 0.500 | 0.9   |",
                    "Missing data | 0.000              | 0.000 | 0.0   |",
                ]
            )
        )

        self.assertEqual(list(espec.columns["c"].numerical_weights), ["n"])

    def test_from_dict_marks_children_by_the_paired_marker(self):
        """
        original_values "See parent column" means a ChildCategoricalColumn
        """

        data = self.categorical_dict(
            [
                "c            | paired_d     | probability_vector |",
                "a            | x            | 1.000              |",
                "Missing data | Missing data | 0.000              |",
            ]
        )
        data["columns"]["d"] = {
            "type": "categorical",
            "original_values": ORIGINAL_VALUES_PAIRED,
            "parent_column": "c",
            "miss_probability": 0.1,
        }

        espec = tm.ExhibitSpec.from_dict(data)
        child = espec.columns["d"]

        self.assertIsInstance(child, tm.ChildCategoricalColumn)
        self.assertEqual((child.parent_column, child.miss_probability), ("c", 0.1))
        self.assertEqual(espec.columns["c"].paired_columns, ["d"])

    def test_from_dict_reads_original_values_from_the_database(self):
        """
        "See DB table: <name>" markers load the table; $ in DB column names are spaces
        """

        DB_TABLE = "temp_v2spec_lookup"

        create_temp_table(
            table_name=DB_TABLE,
            col_names=["my$col", "paired_other$col", "probability_vector", "n"],
            data=[
                ("a", "x", 0.5, 0.25),
                ("b", "y", 0.5, 0.75),
                (MISSING_DATA_STR, MISSING_DATA_STR, 0, 0),
            ],
        )

        data = self.categorical_dict(f"{ORIGINAL_VALUES_DB}: {DB_TABLE}")
        data["columns"]["my col"] = data["columns"].pop("c")

        espec = tm.ExhibitSpec.from_dict(data)
        col = espec.columns["my col"]

        self.assertEqual(col.paired_columns, ["other col"])
        self.assertEqual(
            col.original_values.iloc[:, 0].tolist(), ["a", "b", MISSING_DATA_STR]
        )
        self.assertEqual(col.numerical_weights, {"n": [0.25, 0.75, 0.0]})

    def test_from_dict_and_to_dict_round_trip(self):
        """
        from_dict is the inverse of to_dict
        """

        espec = self.make_full_spec()

        self.assertEqual(tm.ExhibitSpec.from_dict(espec.to_dict()), espec)

    def test_from_dict_does_not_attach_columns_to_other_specs(self):
        """
        Every loaded column belongs to the new spec
        """

        espec = tm.ExhibitSpec.from_dict(self.make_full_spec().to_dict())

        for col in espec.columns.values():
            self.assertIs(col._espec, espec)

    def test_from_yaml_reads_the_inpatients_sample(self):
        """
        Sample spec shipped with the package, given as a str path
        """

        espec = tm.ExhibitSpec.from_yaml(
            package_dir("sample", "_spec", "inpatients_demo.yml")
        )

        self.assertEqual(espec.metadata.number_of_rows, 2000)
        self.assertEqual(espec.metadata.inline_limit, 150)
        self.assertEqual(
            espec.metadata.categorical_columns,
            ["age", "hb_code", "hb_name", "measure", "sex"],
        )
        self.assertEqual(espec.metadata.numerical_columns, ["los", "stays"])
        self.assertEqual(espec.metadata.date_columns, ["quarter_date"])
        self.assertIsInstance(espec.columns["hb_code"], tm.ChildCategoricalColumn)
        self.assertEqual(espec.columns["hb_name"].paired_columns, ["hb_code"])
        self.assertEqual(
            espec.columns["age"].numerical_weights.keys(), {"los", "stays"}
        )
        self.assertAlmostEqual(
            espec.columns["age"].original_values["probability_vector"].sum(), 1.0
        )

    def test_from_yaml_reads_the_uuid_sample(self):
        """
        Sample spec with a UUID column, given as a Path
        """

        espec = tm.ExhibitSpec.from_yaml(
            Path(package_dir("sample", "_spec", "uuid_demo.yml"))
        )

        self.assertEqual(espec.metadata.number_of_rows, 5000)
        self.assertEqual(espec.metadata.uuid_columns, ["record_chi"])
        self.assertEqual(
            espec.columns["record_chi"].frequency_distribution["frequency"].tolist(),
            [1, 2, 3],
        )

    def test_uuid_sample_survives_a_yaml_round_trip(self):
        """
        Compared column by column, leaving out the categorical tables: the "sex" row for
        missing data in uuid_demo.yml has no risk_score cell, which loads as NaN and is
        exported as a 0.001 weight, so that table can't round-trip.
        """

        espec = tm.ExhibitSpec.from_yaml(
            package_dir("sample", "_spec", "uuid_demo.yml")
        )
        loaded = tm.ExhibitSpec.from_dict(yaml.safe_load(espec.to_yaml()))

        self.assertEqual(list(espec.columns), list(loaded.columns))
        self.assertEqual(dict(espec.metadata), dict(loaded.metadata))

        for name, col in espec.columns.items():
            if not isinstance(col, tm.CategoricalColumn):
                with self.subTest(column=name):
                    self.assertEqual(col, loaded.columns[name])

    def test_from_yaml_handles_empty_sections(self):
        """
        Empty "key:" lines are read as None by YAML
        """

        text = (
            "metadata:\n  number_of_rows: 5\n  inline_limit: 30\n  random_seed: 0\n  id: x1\n"
            "  numerical_columns:\n"
            "columns:\n  d:\n    type: date\n"
            "constraints:\nlinked_columns:\nderived_columns:\nmodels:\n"
        )

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "spec.yml"
            path.write_text(text, encoding="utf-8")
            espec = tm.ExhibitSpec.from_yaml(path)

        self.assertEqual(espec.metadata.number_of_rows, 5)
        self.assertEqual(list(espec.columns), ["d"])
        self.assertEqual(espec.linked_columns, [])

    def test_from_yaml_missing_file(self):
        """
        Friendly error from the shared path checker
        """

        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                tm.ExhibitSpec.from_yaml(str(Path(td) / "nope.yml"))

    def test_from_yaml_accepts_string_path(self):
        """
        We should coerce path strings into Path objects to make sure we
        can check things like .suffix.
        """

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "spec.yml"
            spec = tm.ExhibitSpec.from_data(pd.DataFrame({"a": ["x", "y"]}))
            path.write_text(spec.to_yaml(), encoding="utf-8")

            result = tm.ExhibitSpec.from_yaml(str(path))

        self.assertEqual(list(result.columns), ["a"])

    def test_from_yaml_requires_yml_extension(self):
        """
        Anything else is refused before reading
        """

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "spec.txt"
            path.write_text("metadata: {}", encoding="utf-8")

            with self.assertRaisesRegex(TypeError, ".yml"):
                tm.ExhibitSpec.from_yaml(path)

    def sample_frame(self):
        """
        A frame with one column of every kind. hb_name values are longer than hb_code values
        so that the parent of the pair is unambiguous.
        """

        return pd.DataFrame(
            {
                "pid": [1, 1, 2, 3, 4, 5, 6, 7],
                "ints": [1, 2, 3, 4, 5, 6, 7, 8],
                "floats": [1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5],
                "bools": [True, False, True, True, False, True, False, True],
                "dates": pd.date_range("2020-01-01", periods=8, freq="D"),
                "cats": list("ABABABAB"),
                "hb_code": ["S1", "S1", "S2", "S2", "S3", "S3", "S4", None],
                "hb_name": [
                    "Name 1",
                    "Name 1",
                    "Name 2",
                    "Name 2",
                    "Name 3",
                    "Name 3",
                    "Name 4",
                    None,
                ],
            }
        )

    def test_from_data_builds_every_column_type_in_order(self):
        """
        UUID columns first, then numerical, dates and categorical, each alphabetically
        """

        espec = tm.ExhibitSpec.from_data(
            self.sample_frame(), uuid_cols=["pid"], id="v2fd1"
        )

        self.assertEqual(
            list(espec.columns),
            ["pid", "floats", "ints", "dates", "bools", "cats", "hb_code", "hb_name"],
        )
        self.assertEqual(
            {n: type(c) for n, c in espec.columns.items()},
            {
                "pid": tm.UUIDColumn,
                "floats": tm.NumericalColumn,
                "ints": tm.NumericalColumn,
                "dates": tm.DateColumn,
                "bools": tm.CategoricalColumn,
                "cats": tm.CategoricalColumn,
                "hb_code": tm.ChildCategoricalColumn,
                "hb_name": tm.CategoricalColumn,
            },
        )

    def test_from_data_fills_metadata(self):
        """
        Row count and the settings passed in
        """

        espec = tm.ExhibitSpec.from_data(
            self.sample_frame(), id="v2fd2", inline_limit=12
        )

        self.assertEqual(espec.metadata.number_of_rows, 8)
        self.assertEqual(espec.metadata.inline_limit, 12)
        self.assertEqual(espec.metadata.id, "v2fd2")

    def test_from_data_generates_an_id_and_default_inline_limit(self):
        """
        Table ids start with "t" so YAML doesn't need quotes around them
        """

        espec = tm.ExhibitSpec.from_data(self.sample_frame().drop(columns="pid"))

        self.assertTrue(espec.metadata.id.startswith("t"))
        self.assertGreater(len(espec.metadata.id), 1)
        self.assertEqual(espec.metadata.inline_limit, 30)

    def test_from_data_leaves_the_input_untouched(self):
        """
        UUID columns are dropped from a working copy only
        """

        df = self.sample_frame()
        expected = df.copy()

        tm.ExhibitSpec.from_data(df, uuid_cols=["pid"], id="v2fd3")

        assert_frame_equal(df, expected)

    def test_from_data_uuid_column_keeps_the_frequency_distribution(self):
        """
        Six identifiers appear once, one appears twice
        """

        espec = tm.ExhibitSpec.from_data(
            self.sample_frame(), uuid_cols=["pid"], id="v2fd4"
        )
        freq = espec.columns["pid"].frequency_distribution

        self.assertEqual(freq["frequency"].tolist(), [1, 2])
        self.assertAlmostEqual(freq["probability_vector"].iloc[0], 6 / 7)

    def test_from_data_categorical_columns_know_the_numerical_ones(self):
        """
        Weights are generated for every numerical column; booleans are categorical
        """

        espec = tm.ExhibitSpec.from_data(self.sample_frame(), id="v2fd5")

        table = espec.columns["bools"].original_values

        self.assertEqual(table.iloc[:, 0].tolist(), ["False", "True", MISSING_DATA_STR])
        self.assertEqual(
            list(table.columns),
            ["bools", "probability_vector", "floats", "ints", "pid"],
        )
        self.assertAlmostEqual(table["probability_vector"].iloc[0], 3 / 8)

    def test_from_data_detects_paired_columns(self):
        """
        The column with longer values is the parent; the child only keeps its own
        missing rate
        """

        espec = tm.ExhibitSpec.from_data(self.sample_frame(), id="v2fd6")
        parent, child = espec.columns["hb_name"], espec.columns["hb_code"]

        self.assertEqual(parent.paired_columns, ["hb_code"])
        self.assertEqual(
            parent.original_values["paired_hb_code"].tolist(),
            ["S1", "S2", "S3", "S4", MISSING_DATA_STR],
        )
        self.assertEqual(
            (child.parent_column, child.miss_probability), ("hb_name", 0.125)
        )

    def test_from_data_equal_weights_option(self):
        """
        ew=True is passed on to categorical columns
        """

        df = pd.DataFrame({"c": list("AAAAAB"), "n": range(6)})

        normal = tm.ExhibitSpec.from_data(df, id="v2fd7")
        equal = tm.ExhibitSpec.from_data(df, ew=True, id="v2fd7")

        self.assertAlmostEqual(
            normal.columns["c"].original_values["probability_vector"].iloc[0], 5 / 6
        )
        self.assertEqual(
            equal.columns["c"].original_values["probability_vector"].tolist()[:2],
            [0.5, 0.5],
        )

    def test_from_data_accepts_dictionaries(self):
        """
        Both supported dict layouts go through the shared normaliser
        """

        espec = tm.ExhibitSpec.from_data(
            {"columns": ["a", "b"], "data": [[1, "x"], [2, "y"]]}, id="v2fd8"
        )

        self.assertEqual(list(espec.columns), ["a", "b"])
        self.assertEqual(espec.metadata.number_of_rows, 2)

        espec = tm.ExhibitSpec.from_data(
            {"header": ["a", "b"], "rows": [{"a": 1, "b": "x"}]}, id="v2fd8"
        )

        self.assertEqual(espec.metadata.number_of_rows, 1)

    def test_from_data_rejects_unsupported_input(self):
        """
        A list of lists has no column names
        """

        with self.assertRaises(TypeError):
            tm.ExhibitSpec.from_data([[1, 2]])

    def test_from_data_detects_duplicates(self):
        """
        allow_duplicates is on only if the non-numerical columns have repeated rows
        """

        repeated = pd.DataFrame({"c": list("AA"), "d": list("BB")})
        distinct = pd.DataFrame({"c": list("AB"), "d": list("BB")})

        self.assertIs(
            tm.ExhibitSpec.from_data(repeated, id="v2fd9").constraints.allow_duplicates,
            True,
        )
        self.assertIs(
            tm.ExhibitSpec.from_data(distinct, id="v2fd9").constraints.allow_duplicates,
            False,
        )

    def test_from_data_detects_basic_constraints(self):
        """
        One numerical column always below another
        """

        df = pd.DataFrame({"lo": [1, 2, 3, 4], "hi": [5, 6, 7, 8]})

        self.assertEqual(
            tm.ExhibitSpec.from_data(df, id="v2fd10").constraints.basic_constraints,
            ["lo < hi"],
        )

    def test_from_data_user_defined_linked_columns(self):
        """
        They come first in linked_columns with group number 0 and are saved to the DB
        """

        df = pd.DataFrame(
            {"a": list("xxyy") * 3, "b": list("pqrs") * 3, "n": range(12)}
        )

        with patch("exhibit.core.spec.save_predefined_linked_cols_to_db") as saver:
            espec = tm.ExhibitSpec.from_data(
                df, id="v2fd11", user_linked_cols=["a", "b"]
            )

        self.assertEqual(espec.linked_columns, [(0, ["a", "b"])])
        saver.assert_called_once()
        self.assertEqual(saver.call_args.kwargs["id"], "v2fd11")
        self.assertEqual(list(saver.call_args.kwargs["df"].columns), ["a", "b"])

    def test_from_data_hierarchical_linked_columns(self):
        """
        Discovered hierarchies are saved as temp tables, always with a row of missing data
        """

        df = pd.DataFrame(
            {
                "spec name": ["S1", "S1", "S2", "S2", "S3", "S3"] * 4,
                "grp name": ["G1", "G1", "G1", "G1", "G2", "G2"] * 4,
                "n": range(24),
            }
        )

        espec = tm.ExhibitSpec.from_data(df, id="v2fd12")

        self.assertEqual(espec.linked_columns, [(1, ["grp name", "spec name"])])

        table = query_exhibit_database("temp_v2fd12_1")

        self.assertEqual(list(table.columns), ["grp name", "spec name"])
        self.assertEqual(
            table.values.tolist(),
            [
                ["G1", "S1"],
                ["G1", "S2"],
                ["G2", "S3"],
                [MISSING_DATA_STR, MISSING_DATA_STR],
            ],
        )

    def test_from_data_is_repeatable(self):
        """
        Same data and id give the same spec
        """

        first = tm.ExhibitSpec.from_data(
            self.sample_frame(), uuid_cols=["pid"], id="v2fd13"
        )
        second = tm.ExhibitSpec.from_data(
            self.sample_frame(), uuid_cols=["pid"], id="v2fd13"
        )

        self.assertEqual(first, second)

    def test_from_data_accepts_pandas_categorical_dtype_with_nulls(self):
        """
        KNOWN BUG: same root cause as the CategoricalColumn.from_data test - a "category"
        dtype column with nulls makes the whole spec creation fail with a TypeError.
        """

        df = pd.DataFrame(
            {"c": pd.Series(list("abab") + [None], dtype="category"), "n": range(5)}
        )

        espec = tm.ExhibitSpec.from_data(df, id="v2fd15")

        self.assertEqual(
            espec.columns["c"].original_values.iloc[:, 0].tolist(),
            ["a", "b", MISSING_DATA_STR],
        )


if __name__ == "__main__":
    unittest.main()
