import pytest
import os
import numpy as np
import ctypes as C

from fast_slic import Slic
from fast_slic.avx2 import SlicAvx2
from PIL import Image

data_dir = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "data",
)

@pytest.fixture
def fish_image():
    with Image.open(os.path.join(data_dir, "fish.jpg")) as img:
        return np.array(img)

@pytest.fixture
def fish_image_result():
    with Image.open(os.path.join(data_dir, "fish_result.png")) as img:
        return np.array(img)

@pytest.fixture
def fish_image_avx2_result():
    with Image.open(os.path.join(data_dir, "fish_result.avx2.png")) as img:
        return np.array(img)

@pytest.fixture
def fish_image_01_result():
    with Image.open(os.path.join(data_dir, "fish_result.min_size_factor-0.1.png")) as img:
        return np.array(img)

@pytest.fixture
def fish_image_01_avx2_result():
    with Image.open(os.path.join(data_dir, "fish_result.min_size_factor-0.1.avx2.png")) as img:
        return np.array(img)


def test_slic_model_clusters():
    x = np.zeros([480, 640, 3], np.uint8)
    slic = Slic(num_components=100)
    slic.iterate(x)
    for i, cluster in enumerate(slic.slic_model.clusters):
        assert cluster['number'] == i
        assert isinstance(cluster, dict)
        assert len(cluster['yx']) == 2
        assert isinstance(cluster['yx'], tuple)
        assert len(cluster['color']) == 3
        assert isinstance(cluster['color'], tuple)
        assert isinstance(cluster['num_members'], int)


@pytest.mark.parametrize("slic_class", [Slic, SlicAvx2])
def test_slic_model_cluster_colors_are_rgb_when_lab_conversion_enabled(slic_class):
    x = np.zeros([4, 4, 3], np.uint8)
    x[..., 0] = 255

    slic = slic_class(num_components=1, min_size_factor=0)
    slic.iterate(x)

    assert slic.slic_model.clusters[0]['color'] == (255, 0, 0)
    assert tuple(slic.slic_model.to_yxmrgb()[0, 3:]) == (255, 0, 0)


@pytest.mark.parametrize("slic_class", [Slic, SlicAvx2])
def test_slic_model_cluster_colors_are_final_assignment_rgb_without_lab_conversion(slic_class):
    x = np.zeros([5, 1, 3], np.uint8)
    x[:3, 0, 0] = 255
    x[3:, 0, 2] = 255

    slic = slic_class(num_components=1, min_size_factor=0, convert_to_lab=False)
    slic.iterate(x)

    assert slic.slic_model.clusters[0] == dict(
        number=0,
        yx=(2.0, 0.0),
        color=(153.0, 0.0, 102.0),
        num_members=5,
    )


@pytest.mark.parametrize("slic_class", [Slic, SlicAvx2])
def test_slic_model_cluster_centroids_match_final_assignment_when_lab_conversion_enabled(slic_class):
    x = np.random.RandomState(0).randint(0, 256, [7, 7, 3], dtype=np.uint8)

    slic = slic_class(num_components=3, min_size_factor=0)
    assignment = slic.iterate(x, max_iter=2)

    for cluster in slic.slic_model.clusters:
        mask = assignment == cluster["number"]
        ys, xs = np.where(mask)
        colors = x[mask]
        num_members = len(ys)

        expected_yx = (
            float((int(ys.sum()) + num_members // 2) // num_members),
            float((int(xs.sum()) + num_members // 2) // num_members),
        )
        expected_color = tuple(
            float((int(colors[:, ch].sum()) + num_members // 2) // num_members)
            for ch in range(3)
        )

        assert cluster["yx"] == expected_yx
        assert cluster["color"] == expected_color
        assert cluster["num_members"] == num_members



def test_slic_model_clusters_setter():
    x = np.zeros([480, 640, 3], np.uint8)
    slic = Slic(num_components=100)
    slic.iterate(x)
    orig_clusters = slic.slic_model.clusters
    slic.slic_model.clusters = orig_clusters[:10]
    assert len(slic.slic_model.clusters) == 10
    assert slic.slic_model.clusters == orig_clusters[:10]
    assert slic.slic_model.num_components == 10
    assert slic.num_components == 10


def test_slic(fish_image, fish_image_result, fish_image_avx2_result, fish_image_01_result, fish_image_01_avx2_result):
    assert (Slic(num_components=256, min_size_factor=0).iterate(fish_image) == fish_image_result).all()
    assert (SlicAvx2(num_components=256, min_size_factor=0).iterate(fish_image) == fish_image_avx2_result).all()
    assert (Slic(num_components=256, min_size_factor=0.1).iterate(fish_image) == fish_image_01_result).all()
    assert (SlicAvx2(num_components=256, min_size_factor=0.1).iterate(fish_image) == fish_image_01_avx2_result).all()


