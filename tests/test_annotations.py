"""Spec for `Transparent[T]` and `Ignore[T]`, the annotations that mark `transparent` and `ignore`.

An annotation says how a value takes part in the key. It does not change the value: the body gets
the argument as it was passed, and `ty` sees `Transparent[In[int]]` as `int | Node[int]`.

The regression values were recorded from the decorator form before the annotations existed. An
annotation that reproduces them proves that migrating to it keeps every stored artifact.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, assert_type

import pytest

from ediechain import Ignore, In, Node, Runner, Transparent, by_init_params, resolve, task
from ediechain.core.annotations import policies
from ediechain.core.encode import encode
from ediechain.core.registry import register

RUNS: list[str] = []
NONE: tuple[frozenset[str], frozenset[str]] = (frozenset(), frozenset())

TRAIN_DEFAULT = "eff651761807e37a012bfd1ef0e3a04e"
TRAIN_DROPOUT = "923d83193296e07c1aefdd45afa32669"
DISTILL_DEFAULT = "f869aeb3fe66e00c38b2ecb94d4292b6"
DISTILL_42 = "7194a4ae2c51bb0ed25fad2fcf0b3982"
DISTILL_NODE = "6be62073d744cab62744e8b79e82fe4a"
PLAIN = "79474a9ce9b49611273f3f5c670843ab"
ENCODED_B = '{"B":{"dict":{"a":{"str":"x"},"b":{"int":1}}}}'
FIT_B = "b4ed525d5c9e73ee32a5c5fbbf1d096b"


@pytest.fixture(autouse=True)
def _reset_runs():
    RUNS.clear()


@task
def load(path: str) -> list[int]:
    RUNS.append("load")
    return [1, 2, 3]


@task
def train(
    dataset: In[list[int]],
    epochs: int = 10,
    dropout: Transparent[float] = 0.0,
    logger: Ignore[list[str] | None] = None,
) -> int:
    RUNS.append("train")
    if logger is not None:
        logger.append(f"epochs={epochs}")
    return len(resolve(dataset)) * epochs


@task
def teacher() -> int:
    RUNS.append("teacher")
    return 42


@task
def zero() -> int:
    RUNS.append("zero")
    return 0


@task
def distill(teacher: Transparent[In[int | None]] = None) -> int:
    RUNS.append("distill")
    value = resolve(teacher)
    return 0 if value is None else value


@task
def process(value: Transparent[In[int]] = 0) -> int:
    RUNS.append("process")
    result = resolve(value)
    assert_type(value, int | Node[int])
    assert_type(result, int)
    return result + 1


@task
def total(values: Transparent[list[In[int]]] = []) -> int:  # noqa: B006
    RUNS.append("total")
    return sum(resolve(value) for value in values)


@task
def plain(path: str, epochs: int = 10) -> int:
    raise NotImplementedError


@task
def fit(model: object) -> int:
    raise NotImplementedError


class TestRegression:
    """Exact keys from the implementation before annotations, not keys compared with each other."""

    def test_an_annotated_task_keeps_the_decorator_keys(self):
        assert train(load("a.csv")).key == TRAIN_DEFAULT
        assert train(load("a.csv"), dropout=0.5).key == TRAIN_DROPOUT

    def test_transparent_in_keeps_the_decorator_keys(self):
        assert distill().key == DISTILL_DEFAULT
        assert distill(teacher=42).key == DISTILL_42
        assert distill(teacher=teacher()).key == DISTILL_NODE

    def test_a_task_without_annotations_keeps_its_key(self):
        assert plain("a.csv").key == PLAIN


class TestTaskIdentity:
    def test_a_transparent_argument_at_its_default_stays_out_of_the_key(self):
        @task(name="train")
        def before(dataset: In[list[int]], epochs: int = 10, logger: Ignore[list[str] | None] = None) -> int:
            raise NotImplementedError

        assert train(load("a.csv")).key == before(load("a.csv")).key
        assert train(load("a.csv"), dropout=0.0).key == before(load("a.csv")).key

    def test_a_transparent_argument_off_its_default_enters_the_key(self):
        assert train(load("a.csv")).key != train(load("a.csv"), dropout=0.5).key

    def test_an_ignored_argument_never_reaches_the_key(self):
        assert train(load("a.csv")).key == train(load("a.csv"), logger=[]).key

    def test_an_ordinary_argument_at_its_default_stays_in_the_key(self):
        assert train(load("a.csv")).key != train(load("a.csv"), epochs=11).key
        assert train(load("a.csv")).key == train(load("a.csv"), epochs=10).key

    def test_annotations_fill_the_task_definition(self):
        definition = train.definition

        assert definition.transparent == {"dropout"}
        assert definition.ignore == {"logger"}

    def test_the_same_policy_twice_is_one_policy(self):
        @task
        def fn(seed: Transparent[Transparent[int]] = 0) -> int:
            raise NotImplementedError

        assert fn.definition.transparent == {"seed"}

    def test_the_return_annotation_still_picks_the_handler(self):
        assert train.definition.returns is int


class TestValidation:
    def test_transparent_without_a_default_is_rejected(self):
        with pytest.raises(TypeError, match="no default"):

            @task
            def fn(x: Transparent[int]) -> int:
                raise NotImplementedError

    def test_transparent_and_ignore_on_one_parameter_are_rejected(self):
        with pytest.raises(TypeError, match="both"):

            @task
            def fn(x: Transparent[Ignore[int]] = 0) -> int:
                raise NotImplementedError

    def test_an_ignored_parameter_rejects_a_node(self):
        @task
        def fn(x: Ignore[In[int]] = 0) -> int:
            raise NotImplementedError

        assert fn(x=3).key == fn().key
        with pytest.raises(TypeError, match="ignored parameter 'x' received a node"):
            fn(x=teacher())

    def test_a_node_inside_an_ignored_container_is_rejected(self):
        @task
        def fn(x: Ignore[list[In[int]]] = []) -> int:  # noqa: B006
            raise NotImplementedError

        with pytest.raises(TypeError, match="received a node"):
            fn(x=[1, teacher()])


type Seed = Transparent[int]


class TestIntrospection:
    @pytest.mark.parametrize(
        "annotation",
        [
            "Transparent[int] | None",
            "list[Transparent[int]]",
            "In[Transparent[int]]",
            "Annotated[Transparent[int], 'metres']",
            "Seed",
        ],
    )
    def test_a_policy_counts_only_as_the_outermost_annotation(self, annotation: str):
        """Anything else is an ordinary parameter: the safe side, a recompute and never wrong data."""
        namespace: dict[str, Any] = {}
        exec(f"def fn(x: {annotation} = None) -> None: ...", globals(), namespace)  # noqa: S102

        assert policies(namespace["fn"]) == NONE

    def test_unrelated_annotated_metadata_is_not_a_policy(self):
        def fn(x: Annotated[int, "metres"] = 0) -> None: ...

        assert policies(fn) == NONE

    def test_postponed_annotations_are_read(self):
        def fn(x: Transparent[int] = 0) -> None: ...

        assert isinstance(fn.__annotations__["x"], str)
        assert policies(fn) == ({"x"}, set())

    def test_lazy_annotations_are_read(self):
        """`dont_inherit`: without it the code takes this file's `from __future__ import annotations`."""
        source = "def fn(x: Transparent[int] = 0, y: Missing = 0) -> None: ..."
        namespace: dict[str, Any] = {}
        exec(compile(source, "<test>", "exec", dont_inherit=True), globals(), namespace)  # noqa: S102

        assert "__annotate__" in dir(namespace["fn"]) and namespace["fn"].__annotate__ is not None
        assert policies(namespace["fn"]) == ({"x"}, set())

    def test_an_unresolvable_annotation_costs_only_its_own_parameter(self):
        class Local: ...

        def fn(x: Local, y: Transparent[int] = 0) -> None: ...

        assert policies(fn) == ({"y"}, set())


class TestTransparentIn:
    def test_a_literal_default_stays_out_of_the_key(self):
        @task(name="distill")
        def before() -> int:
            raise NotImplementedError

        assert distill().key == before().key
        assert distill(teacher=None).key == before().key

    def test_a_literal_off_the_default_enters_the_key(self):
        assert distill(teacher=42).key != distill().key

    def test_a_node_enters_the_key(self):
        assert distill(teacher=teacher()).key not in {distill().key, distill(teacher=42).key}

    def test_a_node_that_will_return_the_default_still_enters_the_key(self):
        assert process(value=zero()).key != process().key

    def test_a_node_is_an_input(self):
        assert process(value=zero()).inputs == (zero(),)
        assert process().inputs == ()

    def test_a_node_in_a_container_enters_the_key_and_the_graph(self):
        node = total(values=[1, teacher()])

        assert node.key != total().key
        assert node.inputs == (teacher(),)

    def test_wiring_types_check(self):
        assert_type(process(), Node[int])
        assert_type(process(value=zero()), Node[int])


class TestExecution:
    def test_the_upstream_runs_and_its_result_is_substituted(self, tmp_path: Path):
        assert Runner(root=tmp_path).value(distill(teacher=teacher())) == 42
        assert RUNS == ["teacher", "distill"]

    def test_a_node_returning_the_default_runs_apart_from_the_default(self, tmp_path: Path):
        runner = Runner(root=tmp_path)

        assert runner.value(process()) == 1
        assert runner.value(process(value=zero())) == 1
        assert RUNS == ["process", "zero", "process"]

    def test_nodes_in_a_container_are_substituted(self, tmp_path: Path):
        assert Runner(root=tmp_path).value(total(values=[1, teacher()])) == 43

    def test_the_default_spelled_out_reuses_the_stored_artifact(self, tmp_path: Path):
        Runner(root=tmp_path).value(train(load("a.csv")))
        RUNS.clear()

        Runner(root=tmp_path).value(train(load("a.csv"), dropout=0.0, logger=[]))

        assert RUNS == []

    def test_a_transparent_argument_off_its_default_recomputes(self, tmp_path: Path):
        Runner(root=tmp_path).value(train(load("a.csv")))
        RUNS.clear()

        Runner(root=tmp_path).value(train(load("a.csv"), dropout=0.5))

        assert RUNS == ["train"]

    def test_an_ignored_value_reaches_the_body(self, tmp_path: Path):
        lines: list[str] = []

        Runner(root=tmp_path).value(train(load("a.csv"), logger=lines))

        assert lines == ["epochs=10"]


def original_classes() -> tuple[type, type]:
    class A:
        def __init__(self, a: str) -> None:
            self.a = a

    class B(A):
        def __init__(self, a: str, b: int) -> None:
            super().__init__(a)
            self.b = b

    A.__qualname__, B.__qualname__ = "A", "B"
    return A, B


def extended_classes() -> tuple[type, type]:
    class A:
        def __init__(self, a: str) -> None:
            self.a = a

    class B(A):
        def __init__(self, a: str, b: int, c: Transparent[int] = 0) -> None:
            super().__init__(a)
            self.b, self.c = b, c

    A.__qualname__, B.__qualname__ = "A", "B"
    return A, B


class TestClassEvolution:
    def test_the_recorded_encoding_matches_the_original_class(self):
        base, sub = original_classes()
        register(base)(by_init_params())

        assert encode(sub("x", 1)) == ENCODED_B
        assert fit(sub("x", 1)).key == FIT_B

    def test_a_new_transparent_parameter_keeps_the_encoding_and_the_task_key(self):
        base, sub = extended_classes()
        register(base)(by_init_params())

        assert encode(sub("x", 1)) == ENCODED_B
        assert encode(sub("x", 1, c=0)) == ENCODED_B
        assert fit(sub("x", 1)).key == FIT_B

    def test_the_payloads(self):
        _, sub = extended_classes()
        convert = by_init_params()

        assert convert(sub("x", 1)) == {"a": "x", "b": 1}
        assert convert(sub("x", 1, c=0)) == {"a": "x", "b": 1}
        assert convert(sub("x", 1, c=5)) == {"a": "x", "b": 1, "c": 5}


class TestConverterPolicies:
    def test_an_ignored_constructor_parameter_is_excluded(self):
        class Model:
            def __init__(self, lr: float, client: Ignore[object] = None) -> None:
                self.lr, self.client = lr, client

        assert by_init_params()(Model(1.0, client=object())) == {"lr": 1.0}

    def test_a_policy_holds_through_more_than_one_level(self):
        class Base:
            def __init__(self, temperature: Transparent[float] = 1.0) -> None:
                self.temperature = temperature

        class Middle(Base):
            def __init__(self, lr: float) -> None:
                super().__init__()
                self.lr = lr

        class Leaf(Middle):
            def __init__(self, lr: float, depth: int) -> None:
                super().__init__(lr)
                self.depth = depth

        leaf = Leaf(1.0, 3)
        assert by_init_params()(leaf) == {"lr": 1.0, "depth": 3}
        leaf.temperature = 0.5
        assert by_init_params()(leaf) == {"lr": 1.0, "depth": 3, "temperature": 0.5}

    def test_a_redeclared_parameter_takes_the_derived_default(self):
        class Base:
            def __init__(self, temperature: Transparent[float] = 1.0) -> None:
                self.temperature = temperature

        class Ridge(Base):
            def __init__(self, temperature: Transparent[float] = 0.5) -> None:
                super().__init__(temperature)

        convert = by_init_params()

        assert convert(Ridge()) == {}
        assert convert(Ridge(temperature=1.0)) == {"temperature": 1.0}

    def test_a_redeclared_parameter_takes_the_derived_annotation(self):
        class Base:
            def __init__(self, temperature: Transparent[float] = 1.0) -> None:
                self.temperature = temperature

        class Strict(Base):
            def __init__(self, temperature: float = 1.0) -> None:
                super().__init__(temperature)

        assert by_init_params()(Strict()) == {"temperature": 1.0}

    def test_multiple_inheritance_follows_the_mro(self):
        class Loose:
            def __init__(self, seed: Transparent[int] = 0) -> None:
                self.seed = seed

        class Strict:
            def __init__(self, seed: int = 0) -> None:
                self.seed = seed

        class LooseFirst(Loose, Strict): ...

        class StrictFirst(Strict, Loose): ...

        assert by_init_params()(LooseFirst()) == {}
        assert by_init_params()(StrictFirst()) == {"seed": 0}

    def test_skip_private_still_works_beside_annotations(self):
        class Model:
            def __init__(self, lr: float, _cache: int = 0, beta: Transparent[int] = 0) -> None:
                self.lr, self._cache, self.beta = lr, _cache, beta

        assert by_init_params()(Model(1.0, _cache=5)) == {"lr": 1.0}

    def test_a_dataclass_field_carries_the_policy(self):
        @dataclass(frozen=True)
        class Model:
            lr: float
            temperature: Transparent[float] = 1.0

        assert by_init_params()(Model(1.0)) == {"lr": 1.0}

    def test_an_unresolvable_annotation_does_not_break_the_converter(self):
        class Local: ...

        class Model:
            def __init__(self, data: Local, c: Transparent[int] = 0) -> None:
                self.data, self.c = data, c

        assert list(by_init_params()(Model(Local()))) == ["data"]

    def test_transparent_without_a_default_fails_at_the_first_conversion(self):
        class Model:
            def __init__(self, c: Transparent[int]) -> None:
                self.c = c

        convert = by_init_params()
        with pytest.raises(TypeError, match="no default"):
            convert(Model(1))
