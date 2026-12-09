# Marker3D

Ever wondered what a gene's expression spatial profile looks like in 3D `(x, y, value)`?  
As a matter of fact, any continuous spatial value, including an AUCell score or DNA copy number. 

Marker3D is a Panel app for exploring spatial values stored in an AnnData H5AD file.  

It can display one matrix feature, one numeric `adata.obs` field, or aggregate features by a categorical `adata.var` field.    
Aggregation can use the sum, mean, maximum, or number of detected features. Values can come from `adata.X` or a compatible layer.  

The app recognizes common centroid columns in `adata.obs` and spatial coordinate arrays in `adata.obsm`.  
It does not modify the H5AD.  

## Coordinates

Marker3D does not calculate or infer new centroids. It looks for coordinates already stored in the H5AD.

In `adata.obs`, it recognizes common x/y pairs such as `centroid_x_um` and `centroid_y_um`, `cell_centroid_x_um` and `cell_centroid_y_um`, `nucleus_centroid_x_um` and `nucleus_centroid_y_um`, and simpler variants such as `centroid_x`/`centroid_y`, `x_um`/`y_um`, or `x`/`y`.

It also recognizes arrays in `adata.obsm` whose names contain `spatial`, `coord`, or `centroid`. The first two columns are interpreted as x and y. If the file contains more than one valid coordinate source, the app lists all of them in the **Centroid coordinates** dropdown.

## Run

From this directory, run:

```bash
panel serve --show marker3d.py
```

Enter the path to an H5AD file in the app and click **Load H5AD**. The feature filter can narrow the scrollable feature list by any part of a feature name.

## Requirements

The app was tested with:

- Python 3.10.18
- anndata 0.11.4
- numpy 2.0.1
- pandas 2.3.0
- panel 1.8.2
- plotly 7.0.0
- scipy 1.15.2

You could install the Python packages with:

```bash
pip install anndata==0.11.4 numpy==2.0.1 pandas==2.3.0 panel==1.8.2 plotly==7.0.0 scipy==1.15.2
```

Or ask your favorite agent to solve this for you. Have fun  
