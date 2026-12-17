# Reading the GitHub edition

The [complete PDF](PINN_compendium.pdf) is optimised for downloading. Its page text, bookmarks and link counts match the source. The seven atlas datasets each have a companion file ending in `.members.npz` containing the `pred` array. Original sources, notebooks and distribution archives are preserved.

## Restore the exact original package

Run these commands from this folder in a local clone using Python 3.12 and NumPy from [the requirements](robust/requirements.txt). The output directory must be new.

```sh
python restore_originals.py ../pinn-original
cd ../pinn-original
sha256sum -c SHA256SUMS
```

The script joins the source PDF parts and rebuilds the seven uncompressed NumPy files. It verifies each original payload against ORIGINAL_SHA256SUMS and copies the manifest as SHA256SUMS. Use this restored directory for the original scripts, including book.py. No retraining is required. SHA256SUMS in the GitHub edition covers the files as stored here.
