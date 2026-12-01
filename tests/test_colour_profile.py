"""Hồ sơ màu trên ảnh (src/serve/colour_profile.py) dùng cho cfg_v5_12 / cir_v1_08."""
import numpy as np
from PIL import Image

from src.serve.colour_profile import (FAM_IDX, FAMILIES, LABEL_FAMILY, VISUAL_TAU, compute_profile, label_family,
                                      region_for, visual_colour_evidence)


def _img(fill, size=(200, 200), bg=(255, 255, 255), box=(50, 50, 150, 150)):
    im = Image.new("RGB", size, bg)
    im.paste(Image.new("RGB", (box[2] - box[0], box[3] - box[1]), fill), box[:2])
    return im


def test_basic_colours_on_white_background():
    cases = {"yellow": (240, 210, 20), "red": (200, 20, 20), "blue": (30, 60, 200), "black": (15, 15, 15),
             "green": (30, 160, 50), "pink": (240, 150, 190)}
    for fam, rgb in cases.items():
        p = compute_profile(_img(rgb))
        assert abs(p.sum() - 1) < 1e-5
        assert FAMILIES[int(np.argmax(p))] == fam, (fam, dict(zip(FAMILIES, p.round(2))))


def test_background_is_ignored_and_empty_image_has_no_evidence():
    p = compute_profile(_img((240, 210, 20), bg=(255, 255, 255)))
    assert p[FAM_IDX["white"]] < 0.05  # nền trắng không được đếm là màu trắng của sản phẩm
    blank = compute_profile(Image.new("RGB", (100, 100), (255, 255, 255)))
    assert blank.sum() == 0
    assert visual_colour_evidence(blank, "Yellow", VISUAL_TAU) is None


def test_region_excludes_other_garments():
    # "người mẫu": áo trắng ngà ở nửa trên, quần đen ở nửa dưới trên nền xám nhạt
    im = Image.new("RGB", (200, 400), (225, 225, 225))
    im.paste(Image.new("RGB", (120, 170), (252, 250, 245)), (40, 60))   # áo trắng ngà, chênh nền ~40
    im.paste(Image.new("RGB", (100, 170), (20, 20, 20)), (50, 230))     # quần
    whole = compute_profile(im)
    top = compute_profile(im, region_for({"articleType": "Shirts"}))
    assert whole[FAM_IDX["black"]] > 0.3            # đo cả ảnh: quần đen lẫn vào
    assert top[FAM_IDX["black"]] < 0.1              # đo vùng áo: gần như không còn đen
    assert region_for({"articleType": "Sports Shoes"}) is None


def test_label_family_and_evidence():
    assert label_family("Navy Blue") == "blue" and label_family("Gold") == "yellow" and label_family("Multi") is None
    assert label_family(None) is None and label_family("Không có") is None
    prof = np.zeros(len(FAMILIES), np.float32)
    prof[FAM_IDX["yellow"]] = 0.15
    prof[FAM_IDX["black"]] = 0.85
    assert visual_colour_evidence(prof, "Yellow", 0.3) == 0.5
    assert visual_colour_evidence(prof, "Black", 0.3) == 1.0
    assert all(v is None or v in FAMILIES for v in LABEL_FAMILY.values())


def test_new_configs_registered():
    from app.engine_service import CIR_CONFIGS, T2I_CONFIGS, VISUAL_COLOUR_CONFIGS
    assert "cfg_v5_12" in T2I_CONFIGS and "cir_v1_08" in CIR_CONFIGS
    assert set(VISUAL_COLOUR_CONFIGS) == {"cfg_v5_12", "cir_v1_08"}


def test_supply_message():
    from app.components.supply_notice import supply_message
    sup = {"type": "Sweatshirts", "gender": "Men", "colour": "Yellow", "n_supply": 0}
    assert "không có" in supply_message(sup, 10, "cir_v1_08") and "cùng nhóm" in supply_message(sup, 10, "cir_v1_08")
    assert "màu khác" in supply_message({**sup, "n_supply": 3}, 10, "cir_v1_07")
    assert supply_message({**sup, "n_supply": 12}, 10, "cir_v1_08") is None
    assert supply_message(None, 10, "cir_v1_08") is None
