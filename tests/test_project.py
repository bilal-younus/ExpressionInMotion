import unittest
import tempfile
from pathlib import Path
import numpy as np
import torch
from expression_core import *
from dataset_tools import normalized,inventory

class ProjectTests(unittest.TestCase):
    def test_class_aliases(self):
        self.assertEqual(normalized('agree'),'agree_continue')
        self.assertEqual(normalized('I_dont_know'),'clueless')
        self.assertEqual(normalized('thinking_problem-solving'),'thinking_memory')
        self.assertIsNone(normalized('fear_terror'))
    def test_sampling_order_and_endpoints(self):
        sampled=sample_sequence([Path(f'{i}.png') for i in range(20,0,-1)])
        self.assertEqual(len(sampled),8)
        self.assertEqual(sampled[0].name,'1.png'); self.assertEqual(sampled[-1].name,'20.png')
        with self.assertRaises(ValueError): sample_sequence([])
    def test_padding_and_reference(self):
        frames=[np.zeros((100,100,3),np.uint8),np.full((100,100,3),80,np.uint8)]
        x=preprocess(frames)
        self.assertEqual(tuple(x.shape),(1,8,3,224,224))
        self.assertEqual(float(x[:,0].abs().sum()),0.)
        self.assertTrue(torch.equal(x[:,1],x[:,-1]))
        with self.assertRaises(ValueError): preprocess([frames[0]])
        with self.assertRaises(ValueError): preprocess(frames,'fixed_face')
    def test_missing_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError): sample_sequence(folder_frames(temp))
            with self.assertRaises(ValueError): load_model(Path(temp)/'missing.pt')
    def test_dataset_coverage(self):
        rows=[r for r in inventory() if r['actor']!='Emotions6']
        self.assertEqual(len(rows),225)
        self.assertTrue(all(r['class'] in CLASSES for r in rows))
    def test_checkpoint_inference(self):
        model=load_model()
        folder=ROOT/'Emotions1/agree_continue/cam1'
        frames=read_frames(sample_sequence(folder_frames(folder)))
        result=predict_frames(frames,model)
        self.assertAlmostEqual(sum(result['probabilities'].values()),1.,places=5)
        self.assertEqual(len(result['top3']),3)
        motion=motion_metrics([frames[0],frames[0]])
        if motion: self.assertLess(motion['brow'],.001)

if __name__=='__main__': unittest.main()
