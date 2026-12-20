import numpy as np
import pytest

from ambiglyphnet.metadata import GlyphMetadata, check_labels, default_metadata


def test_default_shape_and_dotted():
    md = default_metadata()
    assert md.num_classes == 28
    assert len(md.dotted_classes) == 15
    assert len(md.family_names) == 17
    multi = [f for f in md.family_names if (md.class_family == md.family_names.index(f)).sum() > 1]
    assert len(multi) == 9
    assert md.num_dot_count_classes == 4


def test_relations_follow_structural_hierarchy():
    md = default_metadata(); n = {x: i for i, x in enumerate(md.names)}
    assert md.relation(n["teh"], n["theh"]) == "dot_count_confusion"
    assert md.relation(n["qaf"], n["feh"]) == "dot_count_confusion"
    assert md.relation(n["thal"], n["zain"]) == "skeleton_confusion"
    assert md.relation(n["beh"], n["teh"]) == "dot_count_confusion"
    assert md.relation(n["jeem"], n["khah"]) == "dot_position_confusion"
    assert md.relation(n["alef"], n["alef"]) == "correct"


def test_sibling_mask_singletons_and_symmetry():
    md = default_metadata(); m = md.sibling_mask
    assert np.allclose(m, m.T) and np.all(np.diag(m) == 0)
    assert m[md.names.index("alef")].sum() == 0
    assert m[md.names.index("beh")].sum() == 2


def test_invalid_metadata_rejected():
    recs = default_metadata().to_frame().to_dict("records")
    recs[0]["dot_position"] = "left"
    with pytest.raises(ValueError):
        GlyphMetadata.from_records(recs)
    recs = default_metadata().to_frame().to_dict("records")
    recs[1]["dot_count"] = 0  # beh with position 'below' but no dots
    with pytest.raises(ValueError):
        GlyphMetadata.from_records(recs)


def test_csv_roundtrip(tmp_path):
    md = default_metadata(); md.to_csv(tmp_path / "m.csv")
    md2 = GlyphMetadata.from_csv(tmp_path / "m.csv")
    assert md2.names == md.names and np.array_equal(md2.class_family, md.class_family)


def test_check_labels():
    md = default_metadata()
    assert check_labels([0, 27], md).dtype == np.int64
    with pytest.raises(ValueError):
        check_labels([0, 28], md)
