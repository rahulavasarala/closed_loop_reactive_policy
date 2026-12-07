import csv
import json
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from data_collection.pressure_recorder import PressureRecorder


class PressureRecorderTest(unittest.TestCase):
    def test_inference_fresh_stale_and_interrupted_retry(self):
        client = MagicMock()
        client.mget.return_value = ['1.0', '0.2', '0.4', '2.0']
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(PressureRecorder, '_run', stopped_worker):
            recorder = PressureRecorder(client, 'inference', directory, checkpoint='policy.ckpt', checkpoint_digest='abc')
            recorder.start_trial(1, 1, 1.)
            recorder._sample()
            recorder.set_prediction(1.5, 1.)
            recorder._sample()
            with recorder.lock:
                value, sim, wall = recorder.prediction
                recorder.prediction = (value, sim, wall - 1.)
            recorder._sample()
            first_csv, first_meta = recorder.csv_path, recorder.metadata_path
            recorder.finish_trial('interrupted', 1.5)
            with first_csv.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[0]['predicted_desired_pressure_n'], '')
            self.assertEqual(rows[1]['predicted_desired_pressure_n'], '1.5')
            self.assertEqual(rows[1]['prediction_fresh'], 'True')
            self.assertEqual(rows[2]['prediction_fresh'], 'False')
            self.assertEqual(rows[1]['measured_force_n'], '0.4')
            meta = json.loads(first_meta.read_text())
            self.assertFalse(meta['complete'])
            self.assertEqual((meta['outcome'], meta['checkpoint_digest'], meta['samples']), ('interrupted', 'abc', 3))
            recorder.start_trial(1, 2, 0.)
            recorder._sample()
            second_csv = recorder.csv_path
            recorder.finish_trial('timeout', 15.)
            self.assertNotEqual(first_csv, second_csv)
            with second_csv.open() as stream:
                self.assertEqual(next(csv.DictReader(stream))['predicted_desired_pressure_n'], '')
            self.assertTrue(json.loads(recorder.metadata_path.read_text())['complete'])

    def test_expert_never_reuses_inference_prediction(self):
        client = MagicMock()
        client.mget.return_value = ['1.0', '0.2', '0.4', '2.0']
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(PressureRecorder, '_run', stopped_worker):
            recorder = PressureRecorder(client, 'expert', directory)
            recorder.start_trial(1, 1, 1.)
            recorder.set_prediction(99., 1.)
            recorder._sample()
            recorder.finish_trial('success')
            with recorder.csv_path.open() as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row['desired_pressure_n'], '2.0')
            self.assertEqual(row['predicted_desired_pressure_n'], '')

    def test_no_valid_samples_marks_recording_incomplete(self):
        client = MagicMock()
        client.mget.return_value = [None, None, None, None]
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(PressureRecorder, '_run', stopped_worker):
            recorder = PressureRecorder(client, 'expert', directory)
            recorder.start_trial(1, 1, 0.)
            recorder._sample()
            recorder.finish_trial('success')
            metadata = json.loads(recorder.metadata_path.read_text())
            self.assertFalse(metadata['complete'])
            self.assertEqual(metadata['error'], 'no valid samples')


def stopped_worker(recorder):
    recorder.stop_event.wait()
