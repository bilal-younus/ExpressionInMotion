"""Exercise webcam state transitions without accessing a real camera or opening a GUI."""
import unittest
from unittest.mock import patch,MagicMock
import numpy as np
import live_cam_demo

class WebcamTests(unittest.TestCase):
    def test_trigger_capture_predict_and_cleanup(self):
        cap=MagicMock(); cap.isOpened.return_value=True
        frame=np.zeros((240,320,3),dtype=np.uint8); cap.read.return_value=(True,frame)
        model=MagicMock(); model.preprocess_mode='full_frame'
        prediction={'top3':[('Happy',.5),('Sad',.3),('Thinking',.2)],'tentative':False}
        keys=[32]+[-1]*45+[ord('q')]
        ticks=iter(np.arange(0,20,.2))
        with patch('sys.argv',['live_cam_demo.py']),patch.object(live_cam_demo,'load_model',return_value=model), \
             patch.object(live_cam_demo.cv2,'VideoCapture',return_value=cap), \
             patch.object(live_cam_demo,'face_box',return_value=(20,20,100,100)), \
             patch.object(live_cam_demo.time,'monotonic',side_effect=lambda:next(ticks)), \
             patch.object(live_cam_demo.cv2,'imshow'),patch.object(live_cam_demo.cv2,'waitKey',side_effect=keys), \
             patch.object(live_cam_demo.cv2,'getWindowProperty',return_value=1), \
             patch.object(live_cam_demo.cv2,'destroyAllWindows') as destroy, \
             patch.object(live_cam_demo,'predict_frames',return_value=prediction) as predict, \
             patch.object(live_cam_demo,'motion_metrics',return_value=None):
            live_cam_demo.main()
            self.assertEqual(predict.call_count,1)
            self.assertEqual(len(predict.call_args.args[0]),8)
            cap.release.assert_called_once(); destroy.assert_called_once()

if __name__=='__main__': unittest.main()
