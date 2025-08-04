import copy
import pickle
import os
import cv2
import pandas as pd
import numpy as np


class TaggingSystem:
    def __init__(self, csv_file, background_image, routine_map_file_name, autotag=False):
        self.current_index_list = None
        self.csv_file = csv_file
        with open(routine_map_file_name, 'rb') as f:
            self.routine_map = pickle.load(f)
        heat_map = self.create_heat_map()
        self.background_image = cv2.addWeighted(cv2.imread(background_image), 0.3, heat_map, 0.7, 0)
        self.display_img = None
        self.data = pd.read_csv(self.csv_file)
        self.data['tag'] = np.nan
        self.current_track_list = self.data['track_id'].unique()
        self.current_track = 1
        self.current_track_indx = 0
        self.key_pressed = 0
        self.current_track_df = None
        self.current_index = 0
        self.continous_play = False
        self.title = None

        if autotag:
            self.data['tag'] = 0
            self.data['tag'] = self.data['tag'].astype('Int64')
            self.data.to_csv('tagged.csv', index=False)
        else:
            self.extract_track_data()
            self.run_main_loop()

    def create_heat_map(self):
        heatmap_normalized = self.routine_map / np.max(self.routine_map)
        heatmap_normalized_uint8 = (heatmap_normalized * 255).astype(np.uint8)
        heatmap_color = cv2.applyColorMap(heatmap_normalized_uint8, cv2.COLORMAP_JET)
        return heatmap_color

    def run_main_loop(self):
        while self.key_pressed != 27:  # 'esc'
            self.display_image()
            current_tag = self.data['tag'][self.current_index_list[self.current_index]]
            if pd.isna(current_tag):
                self.title = 'is this an anomaly?'
            elif current_tag == 1:
                self.title = 'Anomaly'
            else:
                self.title = 'Routine'

            if self.key_pressed == 112:  # 'p'
                self.continous_play = not self.continous_play
            if self.key_pressed == 102:  # 'f'
                self.current_index = (self.current_index + 1) % len(self.current_index_list)
            if self.key_pressed == 98:  # 'b'
                self.current_index = (self.current_index - 1) % len(self.current_index_list)
            if self.key_pressed == 121:  # 'y'
                found_pandas = self.data['track_id'] == self.current_track_list[self.current_track_indx]
                self.data.loc[found_pandas, ['tag']] = 1
                self.key_pressed = 32
            if self.key_pressed == 110:  # 'n'
                print(f'self.current_track={self.current_track}')
                found_pandas = self.data['track_id'] == self.current_track_list[self.current_track_indx]
                self.data.loc[found_pandas, ['tag']] = 0
                self.key_pressed = 32
            if self.key_pressed == 32:  # 'space'
                self.current_track = np.clip(self.current_track + 1, 1, 100000000)
                self.current_track_indx = np.clip(self.current_track_indx + 1, 0, len(self.current_track_list) - 1)
                self.extract_track_data()
            if self.key_pressed == 8:  # 'backspace'
                self.current_track_indx = np.clip(self.current_track_indx - 1, 0, len(self.current_track_list))
                self.current_track = np.clip(self.current_track - 1, 1, 100000000)
                self.extract_track_data()

            if self.continous_play:
                self.current_index = (self.current_index + 1) % len(self.current_index_list)

        self.data['tag'] = self.data['tag'].astype('Int64')
        self.data.to_csv('tagged.csv', index=False)

    def extract_track_data(self):
        found_pandas = [False]
        if self.data.empty:
            raise SystemExit("CSV data is empty. Exiting the program.")

        while True not in list(found_pandas) and self.current_track < 1000:
            found_pandas = self.data['track_id'] == self.current_track
            if True in list(found_pandas):
                self.current_track_df = self.data.loc[found_pandas]
                self.current_index_list = self.current_track_df.index
            else:
                if self.key_pressed == 32:
                    self.current_track += 1
                if self.key_pressed == 8:
                    self.current_track -= 1

    def display_image(self):
        current_indx = self.current_index_list[self.current_index]

        bbox_raw = self.current_track_df.loc[current_indx, 'bbox']
        bbox_list = bbox_raw.strip('[]').split(',')
        bbox = [int(np.ceil(float(x))) for x in bbox_list]

        self.display_img = copy.deepcopy(self.background_image)
        track_id = self.current_track_df.loc[current_indx]['track_id']
        object_name = self.current_track_df.loc[current_indx, 'object_name']

        try:
            confidence = float(self.current_track_df.loc[current_indx, 'confidence'])
            confidence = np.round(confidence, 2)
        except ValueError:
            confidence = 0.0

        bbox_image_path = os.path.join(self.current_track_df.loc[current_indx, 'bbox_image_path'])
        self.bbox_image = cv2.imread(bbox_image_path)
        (y_upper_left, x_upper_left, y_lower_right, x_lower_right) = bbox

        counts = np.round(np.mean(self.routine_map[x_upper_left:x_lower_right, y_upper_left:y_lower_right]), 0)

        cv2.putText(self.display_img,
                    f"ID: {track_id}, Obj: {object_name} {confidence}, counts: {counts}",
                    (bbox[0], bbox[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        self.display_img[bbox[1]:bbox[3], bbox[0]:bbox[2], :] = cv2.resize(
            self.bbox_image, [bbox[2] - bbox[0], bbox[3] - bbox[1]])

        cv2.imshow('image', self.display_img)
        cv2.setWindowTitle('image', self.title)
        self.key_pressed = cv2.waitKey(33)


def main():
    app = TaggingSystem("tracked_objects.csv", "background.png", "routine_map.pkl", autotag=False)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
