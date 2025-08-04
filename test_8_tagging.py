import pickle
import cv2
import gdown
# import matplotlib.pyplot as plt
# import matplotlib
# matplotlib.use('TkAgg')
import numpy as np
from main import run_main_anomaly_loop
from tagging import TaggingSystem
import pytest
import os
import params_links
import pandas

@pytest.mark.order(8)
@pytest.mark.parametrize("input_video_name, input_video_link, gt_csv_file_name, gt_csv_file_name_link, csv_output_file_name,"
                         " max_error, csv_input_file_name",
                         [('test1.mp4',
                           params_links.test1_link(),
                          'tagged_gt.csv',
                          params_links.csv_anomaly_link(),
                          'tagged.csv',
                           100,
                           "tracked_objects.csv")
                          ])
def test_check_created_csv_tag(input_video_name, input_video_link, gt_csv_file_name,
                               gt_csv_file_name_link, csv_output_file_name, max_error, csv_input_file_name):
    current_directory = os.getcwd()
    input_video_name = os.path.join(current_directory, input_video_name)

    # הורדת קבצים אם חסרים
    if not os.path.exists(input_video_name):
        gdown.download(input_video_link, input_video_name)
    if not os.path.exists(gt_csv_file_name):
        gdown.download(gt_csv_file_name_link, gt_csv_file_name)

    # טוען את קבצי האמת והפלט
    dataframe_gt = pandas.read_csv(gt_csv_file_name)
    dataframe = pandas.read_csv(csv_input_file_name)

    # הסר עמודת time_date אם קיימת
    for df in [dataframe_gt, dataframe]:
        if 'time_date' in df.columns:
            df.drop(columns=['time_date'], inplace=True)

    # ודא שעמודת tag קיימת
    assert 'tag' in dataframe.columns, "'tag' column not found in output CSV"
    assert 'tag' in dataframe_gt.columns, "'tag' column not found in ground truth CSV"
    assert 'track_id' in dataframe.columns, "'track_id' column not found in output CSV"
    assert 'track_id' in dataframe_gt.columns, "'track_id' column not found in ground truth CSV"

    # מיזוג לפי track_id
    merged = pandas.merge(dataframe_gt, dataframe, on='track_id', suffixes=('_gt', '_pred'))

    # השוואת תגיות לפי track_id
    differences = []
    for idx, row in merged.iterrows():
        if row['tag_gt'] != row['tag_pred']:
            differences.append((row['track_id'], row['tag_gt'], row['tag_pred']))

    # הדפסת הבדלים אם יש
    if differences:
        for track_id, gt, pred in differences:
            print(f"track_id {track_id}: expected tag '{gt}', got '{pred}'")

    assert len(differences) <= max_error, f"Found {len(differences)} mismatches, which exceeds max allowed ({max_error})"
