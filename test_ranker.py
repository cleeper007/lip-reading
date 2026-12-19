import unittest
from unittest.mock import patch

import numpy as np

import engine
import ranker


class DecoderTests(unittest.TestCase):
    def setUp(self):
        self.tokens=['<blank>', '<unk>', '▁YES', '▁NO'] + list('ABCDEFGH') + ['<eos>']

    def prediction(self, ids):
        p=np.full((len(ids),len(self.tokens)),-40.,dtype=np.float32)
        p[np.arange(len(ids)),ids]=0
        return p

    def test_blank_separates_repeats(self):
        best=ranker.candidates(self.prediction([2,2,0,2]),self.tokens)
        self.assertEqual(best['YES YES'][1],[(0,2),(3,2)])

    def test_all_blank_stays_empty(self):
        self.assertEqual(engine.decode(self.prediction([0,0]),self.tokens)['hypothesis'],'')

    def test_original_and_timing_preserved(self):
        with patch.object(ranker,'rerank',return_value=[(1,3)]),patch('pathlib.Path.is_file',return_value=True):
            result=engine.decode(self.prediction([0,2]),self.tokens,3.)
        self.assertEqual(result['visual_only'],'YES')
        self.assertEqual(result['hypothesis'],'NO')
        self.assertEqual(result['emissions'],[dict(second=3.04,piece=' NO')])

    def test_missing_weights(self):
        with patch('pathlib.Path.is_file',return_value=False):
            result=engine.decode(self.prediction([3]),self.tokens)
        self.assertEqual(result['decoder'],'greedy')
        self.assertEqual(result['hypothesis'],'NO')

    def test_reranking_limited_to_candidates(self):
        with patch.object(ranker,'candidates',return_value={'YES':(0,[(2,2)]),'NO':(-.1,[(2,3)])}),patch.object(ranker,'scores',return_value=[(-8,1),(-2,1)]):
            self.assertEqual(ranker.rerank(None,self.tokens),[(2,3)])
