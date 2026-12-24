#!/usr/bin/env python3
"""Folder of synthetic studies for the batch tests, built from the demo case.

Usage: make_batch_tree.py <demo dir with t1/t1c/t2/flair.nii.gz> <out dir>
  siteA/p01/            one case, four NIfTI files, plus a segmentation and a brain mask
  siteA/p02/T1/x.nii.gz one sequence per folder
  pooled/               two cases side by side (c1_t1..., c2_t1...)
  CANARY_ZEBRA/2020/    DICOM (make_dicom.py: canary patient tags), files of all series mixed in
                        one folder without extensions, one file twice, and a text file
  noflair/              FLAIR missing
  odd/                  four files, one with a name that says nothing (assigned by elimination)
  two_t2/               two T2 files that fit equally
  zipped/case.zip       one case as a zip
  broken/               a NIfTI file that is cut short
  empty/                a text file only
And <out dir>_anon: a de-identified DICOM patient as some public sets have it: one folder per
sequence and date (T1w_2021-06-10, FLR_2021-06-10, ...), no descriptions, dates or timing tags, and
another Study Instance UID in every folder; plus a CT as NIfTI"""
import os, shutil, subprocess, sys, zipfile
import nibabel as nib, numpy as np
SRC, OUT = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
if os.path.exists(OUT): shutil.rmtree(OUT)
def put(dst, seqs=('t1', 't1c', 't2', 'flair')):
    for s in seqs:
        p = os.path.join(OUT, dst.format(s=s)); os.makedirs(os.path.dirname(p), exist_ok=True)
        shutil.copy(os.path.join(SRC, s + '.nii.gz'), p)
put('siteA/p01/{s}.nii.gz')
im = nib.load(os.path.join(SRC, 't1.nii.gz')); m = (np.asarray(im.dataobj) > 50).astype(np.uint8)
for n in ('p01_seg', 'hdbet_brain_mask'): nib.save(nib.Nifti1Image(m, im.affine), os.path.join(OUT, 'siteA/p01', n + '.nii.gz'))
put('siteA/p02/{s}/x.nii.gz')
for c in ('c1', 'c2'): put('pooled/' + c + '_{s}.nii.gz')
put('noflair/{s}.nii.gz', ('t1', 't1c', 't2'))
put('odd/{s}.nii.gz', ('t1', 't1c', 't2')); shutil.copy(os.path.join(SRC, 'flair.nii.gz'), os.path.join(OUT, 'odd', 'series7.nii.gz'))
put('two_t2/{s}.nii.gz'); shutil.copy(os.path.join(SRC, 't2.nii.gz'), os.path.join(OUT, 'two_t2', 't2_b.nii.gz'))
os.makedirs(os.path.join(OUT, 'zipped'))
with zipfile.ZipFile(os.path.join(OUT, 'zipped', 'case.zip'), 'w') as z:
    for s in ('t1', 't1c', 't2', 'flair'): z.write(os.path.join(SRC, s + '.nii.gz'), 'in/' + s + '.nii.gz')
put('broken/{s}.nii.gz')
b = open(os.path.join(SRC, 't2.nii.gz'), 'rb').read(); open(os.path.join(OUT, 'broken', 't2.nii.gz'), 'wb').write(b[:len(b) // 2])
os.makedirs(os.path.join(OUT, 'empty')); open(os.path.join(OUT, 'empty', 'notes.txt'), 'w').write('nothing here')
tmp = OUT + '_dcm'
subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'make_dicom.py'), SRC, tmp], check=True, stdout=subprocess.DEVNULL)
import pydicom
from pydicom.uid import generate_uid
A = OUT + '_anon'
if os.path.exists(A): shutil.rmtree(A)
for date in ('2021-06-10', '2021-07-21'):
    for s, n in (('S02', 'T1w'), ('S03', 'T1C'), ('S04', 'T2w'), ('S05', 'FLR')):
        a = os.path.join(A, 'P02', 'DICOM', n + '_' + date); os.makedirs(a); study, series = generate_uid(), generate_uid()
        for k in range(10, 16):
            ds = pydicom.dcmread(os.path.join(tmp, s, 'IM%04d' % k))
            for t in ('SeriesDescription', 'ProtocolName', 'StudyDate', 'RepetitionTime', 'EchoTime', 'InversionTime', 'ContrastBolusAgent'):
                if t in ds: delattr(ds, t)
            ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.SOPInstanceUID = study, series, generate_uid()
            ds.save_as(os.path.join(a, 'MR%d.dcm' % k))
nib.save(im, os.path.join(A, 'P02', 'P02_CT.nii.gz'))
d = os.path.join(OUT, 'CANARY_ZEBRA', '2020'); os.makedirs(d)
n = 0
for r, _, fs in sorted(os.walk(tmp)):
    for f in sorted(fs): n += 1; shutil.move(os.path.join(r, f), os.path.join(d, 'I%05d' % n))
shutil.rmtree(tmp)
shutil.copy(os.path.join(d, 'I00010'), os.path.join(d, 'copy of I00010')); open(os.path.join(d, 'readme.txt'), 'w').write('x')
print('written to', OUT, '-', n, 'DICOM files')
