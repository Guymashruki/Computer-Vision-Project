import gdown
# import matplotlib.pyplot as plt
# import matplotlib
# matplotlib.use('TkAgg')
import numpy as np
from main import run_main_routine_loop, run_main_anomaly_loop
import pytest
import os
import params_links
#*
@pytest.mark.order(2)
@pytest.mark.parametrize("input_video_name, input_video_link, csv_file_name, size",
                         [('test1.mp4',
                           params_links.test1_link(),
                           'tracked_objects.csv',
                           100)
                          ])
def test_check_created_csv_file(input_video_name, input_video_link, csv_file_name, size):
    current_directory = os.getcwd()
    input_video_name = os.path.join(current_directory, input_video_name)
    if not os.path.exists(input_video_name):
        gdown.download(input_video_link, input_video_name)
    run_main_anomaly_loop(input_video_name)
    assert os.path.exists(csv_file_name), f'{csv_file_name} does not exist'
    assert os.path.getsize(csv_file_name) > size, f'{csv_file_name} size is {os.path.getsize(csv_file_name)} bytes'