"""Run directly: python tests/test_ib_metric_standalone.py (no model needed)."""
import contextlib
import importlib.util
import io
import pathlib
import unittest

import numpy as np

path = pathlib.Path(__file__).resolve().parents[1] / 'mmdet/datasets/mpeblink_eval_api.py'
spec = importlib.util.spec_from_file_location('mpeblink_eval_under_test', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class FakeDataset:
    def __init__(self, annotations):
        self.anns = {a['id']: a for a in annotations}

    def getVidIds(self):
        return [1, 2, 3]  # Video 3 has neither GT nor predictions.

    def getCatIds(self):
        return [1]

    def getAnnIds(self, vidIds, catIds=None):
        return [i for i, a in self.anns.items()
                if a['video_id'] in vidIds and
                (not catIds or a['category_id'] in catIds)]

    def loadAnns(self, ids):
        if not isinstance(ids, (list, tuple, np.ndarray)):
            ids = [ids]
        return [self.anns[i] for i in ids]


def instance(identifier, vid, box, detection=False):
    result = {'id': identifier, 'video_id': vid, 'category_id': 1,
              'bboxes': [box], 'avg_area': box[2] * box[3]}
    if detection:
        result.update(score=0.9, blinks_converted=[[1, 3, 0.9]])
    else:
        result.update(blinks=[[1, 3]])
    return result


def run(gt, dt):
    evaluator = module.MPEblinkEval(FakeDataset(gt), FakeDataset(dt), 'bbox')
    with contextlib.redirect_stdout(io.StringIO()), np.errstate(divide='ignore', invalid='ignore'):
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.action_ap()
        evaluator.summarize()
    return evaluator


class TestIB(unittest.TestCase):
    def test_counts_blink_ap_and_noncontiguous_gt_ids(self):
        gts = [instance(41, 1, [0, 0, 10, 10]), instance(97, 2, [0, 0, 10, 10])]
        dts = [instance(8, 1, [0, 0, 10, 10], True),
               instance(9, 1, [30, 30, 10, 10], True)]
        e = run(gts, dts)
        self.assertEqual(e.ib_metrics['counts'], {'TP': 1, 'FP': 1, 'FN': 1})
        self.assertEqual(e.blink_eval_info[0]['gt_data'][0]['gt_ID'], 41)
        self.assertAlmostEqual(e.ib_metrics['IB'], 1 / (2 + 1e-6))
        self.assertAlmostEqual(e.ib_metrics['IB50'], 1 / (2 + 1e-6))
        self.assertAlmostEqual(e.ib_metrics['IB75'], 1 / (2 + 1e-6))
        self.assertAlmostEqual(e.stats[0], 51 / 101)  # 101-point instance AP.

    def test_no_matches_and_empty_data(self):
        e = run([instance(41, 1, [0, 0, 10, 10])],
                [instance(8, 1, [30, 30, 10, 10], True)])
        self.assertEqual(e.ib_metrics['counts'], {'TP': 0, 'FP': 1, 'FN': 1})
        self.assertEqual(e.ib_metrics['IB'], 0)
        empty = run([], [])
        self.assertEqual(empty.ib_metrics['counts'], {'TP': 0, 'FP': 0, 'FN': 0})
        self.assertEqual(empty.ib_metrics['IB'], 0)
        no_gt = run([], [instance(8, 1, [30, 30, 10, 10], True)])
        self.assertEqual(no_gt.ib_metrics['counts'], {'TP': 0, 'FP': 1, 'FN': 0})
        self.assertEqual(no_gt.ib_metrics['IB'], 0)

    def test_ignore_and_max_detections(self):
        e = module.MPEblinkEval(FakeDataset([]), FakeDataset([]), 'bbox')
        e._paramsEval = e.params
        e.evalImgs = [{'aRng': e.params.areaRng[0],
                       'dtMatches': np.array([[41, 0, 0] + [0] * 98] * 10),
                       'gtMatches': np.array([[8, 0, 0]] * 10),
                       'dtIgnore': np.array([[0, 1, 0] + [1] * 97 + [0]] * 10),
                       'gtIgnore': np.array([0, 0, 1])}]
        self.assertEqual(e._ib_instance_counts(), {'TP': 1, 'FP': 1, 'FN': 1})
        e.params.maxDets = [1, 10, 100, 200]
        with self.assertRaises(ValueError):
            e._ib_instance_counts()


if __name__ == '__main__':
    unittest.main()
