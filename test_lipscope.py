import unittest,tempfile
from pathlib import Path
from unittest.mock import patch
import engine,server
from mcp.server.mcpserver.exceptions import ToolError

class LipScopeTests(unittest.TestCase):
    def test_scope(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(engine,'SHARED',Path(folder)):
            root=Path(folder)
            for name in ['demo.mov','ignore.txt','.hidden.mp4']:
                (root/name).touch()
            (root/'link.mp4').symlink_to(root/'demo.mov')
            self.assertEqual(server.list_clips(),['demo.mov'])
            with self.assertRaises(ToolError):
                server.read_lips('../demo.mov')
    def test_duration(self):
        for length in [0,21,float('nan')]:
            with self.assertRaises(ValueError):
                engine.analyze('unused',0,length)
    def test_weights(self):
        session,tokens=engine.model()
        self.assertEqual(len(tokens),5049)
        self.assertEqual(session.get_inputs()[0].name,'video')
        self.assertTrue(engine.cv.FaceDetectorYN.create(str(engine.ROOT/'face.onnx'),'',(640,480)))

if __name__=='__main__': unittest.main()
