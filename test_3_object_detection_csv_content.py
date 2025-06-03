import pickle
import cv2
import gdown
import numpy as np
from main import run_main_anomaly_loop
import pytest
import os
import params_links
import pandas as pd


@pytest.mark.order(3)
@pytest.mark.parametrize(
    "input_video_name, input_video_link, gt_csv_file_name, gt_csv_file_name_link, csv_file_name, max_error", [
        ('test1.mp4',
         params_links.test1_link(),
         'tracked_objects_gt.csv',
         params_links.csv_anomaly_link(),
         'tracked_objects.csv',
         100)
    ])
def test_check_created_csv_bbox(input_video_name, input_video_link, gt_csv_file_name,
                                gt_csv_file_name_link, csv_file_name, max_error):
    current_directory = os.getcwd()
    input_video_name = os.path.join(current_directory, input_video_name)

    if not os.path.exists(input_video_name):
        gdown.download(input_video_link, input_video_name)
    if not os.path.exists(gt_csv_file_name):
        gdown.download(gt_csv_file_name_link, gt_csv_file_name)

    # E*nsure tracked_objects.csv exists and is not empty
    assert os.path.exists(csv_file_name), f"{csv_file_name} does not exist"
    assert os.path.getsize(csv_file_name) > 0, f"{csv_file_name} is empty"

    # Load CSVs
    dataframe_gt = pd.read_csv(gt_csv_file_name)
    dataframe = pd.read_csv(csv_file_name)

    print("\n=== Ground Truth CSV (first 3 rows) ===")
    print(dataframe_gt.head(3))
    print("\n=== Tracked Objects CSV (first 3 rows) ===")
    print(dataframe.head(3))

    columns_to_check = ['track_id', 'object_name']

    # Ensure both dataframes have at least 3 rows
    min_len = min(len(dataframe_gt), len(dataframe))
    rows_to_compare = min(min_len, 3)

    if rows_to_compare == 0:
        assert False, "One of the dataframes is empty, cannot compare"

    # Reset index to avoid misaligned comparison
    df_gt = dataframe_gt[columns_to_check].iloc[:rows_to_compare].reset_index(drop=True)
    df_out = dataframe[columns_to_check].iloc[:rows_to_compare].reset_index(drop=True)

    # Compare the rows
    diff = ~(df_gt == df_out)

    for column in columns_to_check:
        for row_index in diff.index[diff[column]]:
            gt_val = df_gt.at[row_index, column]
            test_val = df_out.at[row_index, column]
            assert False, (
                f"Difference in '{column}' at row {row_index}: "
                f"GT='{gt_val}', Detected='{test_val}'"
            )

    print("✅ test_check_created_csv_bbox passed successfully.")
