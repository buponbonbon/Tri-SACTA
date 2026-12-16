# Original feature inputs

This folder copies the V20 input readers, trainer and rank rule
used by the V21 reconstruction and sparse checks.

Use /tmp/v21inputs as the data root. Obtain these original archives under
their respective provider terms. data.py verifies the expected files and
defines the fixed splits.

1. Run python support/v20/prepare.py --uci --data /tmp/v21inputs for
   [UCI Multiple Features](https://doi.org/10.24432/C5HC70)
   and [UCI HAR](https://doi.org/10.24432/C54S4K).
2. Obtain the [MM-IMDb HDF5 release](https://archive.org/details/mmimdb).
   Run python support/v20/prepare.py --movies /path/to/mmimdb.hdf5
   --data /tmp/v21inputs to export the original arrays.
3. Save [VGGish audio](https://drive.google.com/file/d/1F6p4BAOY-i0fDXUOhG7xHuw_fnO5exBS/view)
   as ave-audio.h5, [pooled vision](https://drive.google.com/file/d/1l-c8Kpr5SZ37h-NpL7o9u8YXBNVlX_Si/view)
   as ave-visual.h5 and [pinned AVE annotations](https://raw.githubusercontent.com/YapengTian/AVE-ECCV18/93f843fed72fb17394df76330df958b0c2dbde76/data/Annotations.txt)
   as Annotations.txt in /tmp/v21inputs/tri-v18-mtap/.
