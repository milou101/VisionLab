from tools.dataset_tools import inspect_dataset_structure
from tools.dimension_tools import analyze_dimensions
from tools.duplicate_tools import find_duplicates
from tools.preprocessing_tools import recommend_preprocessing
from tools.quality_tools import analyze_image_quality


def test_recommendations(synthetic_dataset):
    plan = recommend_preprocessing(
        inspect_dataset_structure(synthetic_dataset), analyze_image_quality(synthetic_dataset),
        find_duplicates(synthetic_dataset), analyze_dimensions(synthetic_dataset))
    by = {r.operation: r for r in plan.recommendations}
    assert by["resize_to_fixed_input_size"].status == "not_needed"      # all same size
    assert by["grayscale_conversion"].status == "not_needed"            # color images
    assert by["group_aware_train_val_test_split"].status == "recommended"
    assert by["resolve_cross_class_duplicates"].status == "needs_review"
    assert by["pixel_normalization"].category == "necessary"
    assert all(not r.executed for r in plan.recommendations)
    assert plan.suggested_channels == 3
