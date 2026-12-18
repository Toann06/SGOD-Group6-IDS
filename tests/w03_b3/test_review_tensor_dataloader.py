import csv, json, subprocess, sys, tempfile, unittest
from pathlib import Path
import numpy as np

ROOT=Path(__file__).parents[2]; SCRIPT=ROOT/'scripts'/'w03_b3'/'review_tensor_dataloader.py'
def make_export(folder, bad_batch=False, bad_dtype=False):
    folder.mkdir(); x=np.arange(72,dtype=np.float32).reshape(4,18); y=np.array([0,1,1,0],dtype=np.int64); np.save(folder/'X.npy',x); np.save(folder/'y.npy',y)
    with (folder/'metadata.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['source_file','source_line','mapped_label']); w.writeheader()
        for i,label in enumerate(y): w.writerow({'source_file':'fixture.csv','source_line':i+1,'mapped_label':label})
    b=folder/'batches'; b.mkdir(); np.save(b/'X_batch_0001.npy',x[:2]); np.save(b/'y_batch_0001.npy',y[:2]); np.save(b/'X_batch_0002.npy',x[:2] if bad_batch else x[2:]); np.save(b/'y_batch_0002.npy',y[2:])
    r={'feature_order':[f'f{i}' for i in range(18)],'X_shape':[4,18],'y_shape':[4],'X_dtype':'float64' if bad_dtype else 'float32','y_dtype':'int64','n_batches':2,'batches':[{'batch':1,'X_shape':[2,18],'y_shape':[2]},{'batch':2,'X_shape':[2,18],'y_shape':[2]}]}; (folder/'report.json').write_text(json.dumps(r))
class Tests(unittest.TestCase):
    def audit(self, **kw):
        root=Path(tempfile.mkdtemp()); source=root/'export'; make_export(source,**kw); out=root/'audit.json'; p=subprocess.run([sys.executable,str(SCRIPT),'--input-dir',str(source),'--output',str(out)],capture_output=True,text=True); return p,json.loads(out.read_text())
    def test_valid_export_passes_but_is_not_partition_ready(self):
        p,r=self.audit(); self.assertEqual(p.returncode,0); self.assertTrue(r['tensor_batch_contract_pass']); self.assertFalse(r['partition_ready'])
    def test_non_reconstructing_batch_fails(self):
        p,r=self.audit(bad_batch=True); self.assertNotEqual(p.returncode,0); self.assertIn('concatenated X batches do not reconstruct X',r['errors'])
    def test_report_dtype_mismatch_fails(self):
        p,r=self.audit(bad_dtype=True); self.assertNotEqual(p.returncode,0); self.assertIn('X dtype differs from report',r['errors'])
if __name__=='__main__': unittest.main()
