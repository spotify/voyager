#
# Copyright 2022-2023 Spotify AB
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from io import BytesIO

import numpy as np
import pytest

import voyager


@pytest.mark.parametrize(
    "num_dimensions,num_elements",
    [
        (4, 1_024),
        (16, 1_024),
        (128, 512),
        (256, 256),
        (4096, 128),
    ],
)
@pytest.mark.parametrize(
    "space",
    [voyager.Space.Euclidean, voyager.Space.Cosine],
    ids=lambda x: x.name if hasattr(x, "name") else str(x),
)
@pytest.mark.parametrize(
    "storage_data_type,distance_tolerance,recall_tolerance",
    [
        (voyager.StorageDataType.E4M3, 0.03, 0.4),
        (voyager.StorageDataType.Float8, 0.03, 0.5),
        (voyager.StorageDataType.Float32, 2e-7, 1.0),
    ],
    ids=lambda x: x.name if hasattr(x, "name") else str(x),
)
def test_create_and_query(
    num_dimensions: int,
    num_elements: int,
    space: voyager.Space,
    storage_data_type: voyager.StorageDataType,
    distance_tolerance: float,
    recall_tolerance: float,
    tmp_path,
):
    input_data = np.random.random((num_elements, num_dimensions)).astype(np.float32) * 2 - 1
    if storage_data_type == voyager.StorageDataType.Float8:
        input_data = np.round(input_data * 127) / 127

    ids = list(range(len(input_data)))

    index = voyager.Index(
        space=space,
        num_dimensions=num_dimensions,
        ef_construction=num_elements,
        M=20,
        storage_data_type=storage_data_type,
    )

    assert str(space).split(".")[-1] in repr(index)
    assert str(num_dimensions) in repr(index)
    assert str(storage_data_type).split(".")[-1] in repr(index)

    index.ef = num_elements

    assert index.add_items(input_data, ids) == ids

    assert len(index) == num_elements
    assert len(index) == index.num_elements

    labels, distances = index.query(input_data, k=1)
    matches = np.sum(labels[:, 0] == np.arange(len(input_data)))
    assert matches / len(input_data) >= recall_tolerance
    np.testing.assert_allclose(
        distances[:, 0],
        np.zeros(len(input_data)),
        atol=(distance_tolerance * num_dimensions),
    )

    np.testing.assert_equal(set(ids), set(index.ids))

    # Test the single-query interface too:
    for i, vector in enumerate(input_data):
        labels, distances = index.query(vector, k=1)
        if storage_data_type != voyager.StorageDataType.Float32:
            pass
        else:
            assert labels[0] == i
        assert distances[0] < (distance_tolerance * num_dimensions)

    labels, _ = index.query(list(input_data[0]), k=len(ids))
    assert set(ids) == set(labels)

    output_file = tmp_path / "index.voy"
    index.save(str(output_file))
    assert output_file.stat().st_size > 0
    assert len(index.as_bytes()) > 0
    assert len(bytes(index)) > 0
    assert index.as_bytes() == output_file.read_bytes()

    with BytesIO() as f:
        index.save(f)
        assert index.as_bytes() == f.getvalue()


@pytest.mark.parametrize(
    "space,expected_distances",
    [
        (voyager.Space.Euclidean, [[0.0, 1.0, 2.0, 2.0, 2.0]]),
        (voyager.Space.InnerProduct, [[-2.0, -1.0, 0.0, 0.0, 0.0]]),
        (voyager.Space.Cosine, [[0, 1.835e-01, 4.23e-01, 4.23e-01, 4.23e-01]]),
    ],
)
@pytest.mark.parametrize("right_dimension", list(range(1, 128, 3)))
@pytest.mark.parametrize("left_dimension", list(range(1, 32, 5)))
def test_spaces(space, expected_distances, left_dimension, right_dimension):
    input_data = np.array(
        [
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
        ]
    )
    data2 = np.concatenate(
        [
            np.zeros([input_data.shape[0], left_dimension]),
            input_data,
            np.zeros([input_data.shape[0], right_dimension]),
        ],
        axis=1,
    )

    num_dimensions = data2.shape[1]
    index = voyager.Index(space=space, num_dimensions=num_dimensions, ef_construction=100, M=16)
    index.ef = 10
    index.add_items(data2)

    _labels, distances = index.query(np.asarray(data2[-1:]), k=5)
    np.testing.assert_allclose(distances, expected_distances, atol=1e-3)


@pytest.mark.parametrize(
    "num_dimensions,num_elements",
    [
        (4, 1_024),
        (16, 1_024),
        (128, 512),
        (256, 256),
        (4096, 128),
    ],
)
@pytest.mark.parametrize(
    "space",
    [
        voyager.Space.Euclidean,
        voyager.Space.InnerProduct,
        # Note: Cosine is not included here, as vectors are normalized when stored in the index.
    ],
)
def test_get_vectors(num_dimensions: int, num_elements: int, space):
    input_data = np.random.random((num_elements, num_dimensions)).astype(np.float32) * 2 - 1
    index = voyager.Index(space=space, num_dimensions=num_dimensions)

    labels = list(range(num_elements))

    # Before adding anything, getting any labels should fail
    with pytest.raises(RuntimeError):
        index.get_vectors(labels)

    index.add_items(input_data, labels)

    with pytest.raises(TypeError):
        index.get_vectors(labels[0])

    for expected_vector, label in zip(input_data, labels):
        np.testing.assert_equal(index.get_vector(label), expected_vector)

    np.testing.assert_equal(index.get_vectors(labels), input_data)


@pytest.mark.parametrize(
    "num_dimensions,num_elements",
    [
        (4, 1_024),
        (16, 1_024),
        (128, 512),
        (256, 256),
        (4096, 128),
    ],
)
@pytest.mark.parametrize("space", [voyager.Space.Euclidean, voyager.Space.Cosine])
@pytest.mark.parametrize(
    "storage_data_type",
    [voyager.StorageDataType.Float8, voyager.StorageDataType.Float32],
)
def test_load_from_file_buffer(
    num_dimensions: int,
    num_elements: int,
    space: voyager.Space,
    storage_data_type: voyager.StorageDataType,
):
    input_data = np.random.random((num_elements, num_dimensions)).astype(np.float32) * 2 - 1
    if storage_data_type == voyager.StorageDataType.Float8:
        input_data = np.round(input_data * 127) / 127

    index = voyager.Index(
        space=space,
        num_dimensions=num_dimensions,
        ef_construction=num_elements,
        M=20,
        storage_data_type=storage_data_type,
    )

    index.add_items(input_data)
    with BytesIO(index.as_bytes()) as f:
        reloaded = voyager.Index.load(
            file_like=f,
            space=space,
            num_dimensions=num_dimensions,
            storage_data_type=storage_data_type,
        )

    labels = list(range(num_elements))
    np.testing.assert_equal(index.get_vectors(labels), reloaded.get_vectors(labels))


@pytest.mark.parametrize(
    "num_dimensions,num_elements",
    [
        (4, 1_024),
        (16, 1_024),
        (128, 512),
        (256, 256),
        (4096, 128),
    ],
)
@pytest.mark.parametrize("space", [voyager.Space.Euclidean, voyager.Space.Cosine])
@pytest.mark.parametrize(
    "initial_data_type,reloaded_data_type",
    [
        (voyager.StorageDataType.Float8, voyager.StorageDataType.Float32),
        (voyager.StorageDataType.Float32, voyager.StorageDataType.Float8),
    ],
)
def test_load_incorrect_type(
    num_dimensions: int,
    num_elements: int,
    space: voyager.Space,
    initial_data_type: voyager.StorageDataType,
    reloaded_data_type: voyager.StorageDataType,
):
    """
    Ensure that if loading a Float8 index as a Float32 index (or vice versa)
    Voyager catches the issue.
    """
    input_data = np.random.random((num_elements, num_dimensions)).astype(np.float32) * 2 - 1
    if initial_data_type == voyager.StorageDataType.Float8:
        input_data = np.round(input_data * 127) / 127

    index = voyager.Index(
        space=space,
        num_dimensions=num_dimensions,
        ef_construction=num_elements,
        M=20,
        storage_data_type=initial_data_type,
    )

    index.add_items(input_data)
    with BytesIO(index.as_bytes()) as f, pytest.raises(ValueError):
        voyager.Index.load(
            file_like=f,
            space=space,
            num_dimensions=num_dimensions,
            storage_data_type=reloaded_data_type,
        )


@pytest.mark.parametrize("space", [voyager.Space.Euclidean, voyager.Space.Cosine])
@pytest.mark.parametrize("query_ef,rank_tolerance", [(1, 500), (2, 75), (100, 1)])
def test_query_ef(space: voyager.Space, query_ef: int, rank_tolerance: int):
    """ "
    Test to ensure that querying with random vectors will return sufficiently correct results at varying levels of
    query_ef
    """
    np.random.seed(123)
    num_dimensions = 32
    num_elements = 1_000
    input_data = np.random.random((num_elements, num_dimensions)).astype(np.float32) * 2 - 1

    index = voyager.Index(space=space, num_dimensions=num_dimensions, ef_construction=num_elements, M=20)

    index.ef = num_elements
    index.add_items(input_data)

    # Query with a high query_ef to get the "correct" results
    closest_labels_per_vector, _ = index.query(input_data, k=num_elements, query_ef=num_elements)

    labels, _ = index.query(input_data, k=1, query_ef=query_ef)
    for vector_index, returned_labels in enumerate(labels):
        returned_label = returned_labels[0]
        actual_rank = list(closest_labels_per_vector[vector_index]).index(returned_label)
        assert actual_rank < rank_tolerance

    # Test the single-query interface too:
    for vector_index, vector in enumerate(input_data):
        returned_labels, _ = index.query(vector, k=1, query_ef=query_ef)
        returned_label = returned_labels[0]
        actual_rank = list(closest_labels_per_vector[vector_index]).index(returned_label)
        assert actual_rank < rank_tolerance


@pytest.mark.parametrize("num_dimensions", [4])
@pytest.mark.parametrize("num_elements", [100, 1_000])
@pytest.mark.parametrize("space", [voyager.Space.Euclidean, voyager.Space.InnerProduct])
@pytest.mark.parametrize(
    "storage_data_type,tolerance",
    [
        (voyager.StorageDataType.Float8, 0.01),
        (voyager.StorageDataType.Float32, 0.01),
        (voyager.StorageDataType.E4M3, 0.075),
    ],
)
def test_add_single_item(
    num_dimensions: int,
    num_elements: int,
    space: voyager.Space,
    storage_data_type: voyager.StorageDataType,
    tolerance: float,
):
    np.random.seed(123)
    input_data = np.random.random((num_elements, num_dimensions)).astype(np.float32) * 2 - 1
    index = voyager.Index(
        space=space,
        num_dimensions=num_dimensions,
        storage_data_type=storage_data_type,
    )

    labels = list(range(num_elements))

    # Before adding anything, getting any labels should fail
    with pytest.raises(RuntimeError):
        index.get_vectors(labels)

    for label, item in zip(labels, input_data):
        index.add_item(item, label)

    with pytest.raises(TypeError):
        index.get_vectors(labels[0])

    for expected_vector, label in zip(input_data, labels):
        np.testing.assert_allclose(index.get_vector(label), expected_vector, atol=tolerance)

    np.testing.assert_allclose(index.get_vectors(labels), input_data, atol=tolerance)


def test_accuracy_for_inner_product():
    space = voyager.Space.InnerProduct
    num_dimensions = 1024

    rng = np.random.default_rng(1)
    input_data = rng.random(size=(10000, num_dimensions))
    index = voyager.Index(space=space, num_dimensions=num_dimensions)

    # Sort the data descending by norm:
    norms = np.sqrt(np.sum(np.power(input_data, 2), axis=1))
    input_data = input_data[np.argsort(norms)[::-1]]
    norms = np.sqrt(np.sum(np.power(input_data, 2), axis=1))
    assert list(norms) == sorted(norms, reverse=True)

    # Don't insert in batch; this guarantees deterministic ordering.
    for vector in input_data:
        index.add_item(vector)

    query = rng.random(size=num_dimensions)
    expected_distances = np.dot(input_data, np.expand_dims(query, -1))
    neighbors, distances = index.query(query, k=3, query_ef=10)
    assert neighbors[0] == np.argmax(expected_distances)
    assert abs(distances[0] - (1.0 - np.amax(expected_distances))) < 0.01


def _strided_view(input_data: np.ndarray) -> np.ndarray:
    # A structured array puts an int64 "id" field between each vector so
    # data["vec"] is a view where the rows are not next to each other in memory
    structured = np.zeros(
        len(input_data),
        dtype=[("id", np.int64), ("vec", np.float32, input_data.shape[1])],
    )
    structured["vec"] = input_data
    view = structured["vec"]
    assert not view.flags["C_CONTIGUOUS"]
    return view


@pytest.mark.parametrize("num_dimensions,num_elements", [(4, 100), (128, 300)])
@pytest.mark.parametrize("space", [voyager.Space.Euclidean, voyager.Space.InnerProduct])
def test_add_items_non_contiguous(num_dimensions: int, num_elements: int, space: voyager.Space):
    np.random.seed(123)
    input_data = np.random.random((num_elements, num_dimensions)).astype(np.float32) * 2 - 1
    index = voyager.Index(space=space, num_dimensions=num_dimensions)

    labels = index.add_items(_strided_view(input_data))

    np.testing.assert_equal(index.get_vectors(labels), input_data)


@pytest.mark.parametrize("num_dimensions,num_elements", [(4, 100), (128, 300)])
@pytest.mark.parametrize("space", [voyager.Space.Euclidean, voyager.Space.Cosine])
def test_query_non_contiguous(num_dimensions: int, num_elements: int, space: voyager.Space):
    np.random.seed(123)
    input_data = np.random.random((num_elements, num_dimensions)).astype(np.float32) * 2 - 1
    index = voyager.Index(space=space, num_dimensions=num_dimensions, ef_construction=num_elements)
    index.ef = num_elements
    labels = index.add_items(input_data, num_threads=1)

    expected_labels, expected_distances = index.query(input_data, k=1)
    actual_labels, actual_distances = index.query(_strided_view(input_data), k=1)

    np.testing.assert_equal(actual_labels, expected_labels)
    np.testing.assert_allclose(actual_distances, expected_distances)
    np.testing.assert_equal(actual_labels[:, 0], labels)


@pytest.mark.parametrize("space", [voyager.Space.Euclidean, voyager.Space.InnerProduct])
def test_add_item_non_contiguous(space: voyager.Space):
    np.random.seed(123)
    input_data = np.random.random((10, 16)).astype(np.float32) * 2 - 1
    # rows of a column major array are strided 1-d views
    fortran_data = np.asfortranarray(input_data)
    index = voyager.Index(space=space, num_dimensions=16)

    for row in fortran_data:
        assert not row.flags["C_CONTIGUOUS"]
        label = index.add_item(row)
        np.testing.assert_equal(index.get_vector(label), input_data[label])
