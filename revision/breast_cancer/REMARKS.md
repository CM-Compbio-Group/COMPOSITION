Thanks for bringing up the important suggestion regarding the stochasticity of COMPOSITION. For this, I’ve uploaded the outputs of COMPOSITION with 16 different seeds at https://github.com/CM-Compbio-Group/COMPOSITION/tree/main/revision/breast_cancer. 

```python
hid_dim=128; num_topics=32; n_celltypes=20
model = VGAE(ProdLDAEncoder(data.num_features, hid_dim, num_topics))
model.load_state_dict(torch.load("260320_model_seed3_3390532.pth"))
model_ff = FFPredict(num_topics, n_celltypes)
model_ff.load_state_dict(torch.load("260320_model_ff_seed3_3390532.pth"))
model_ct = VAE(data.num_features, hid_dim, 1, num_categories=n_celltypes)
model_ct.load_state_dict(torch.load("260320_model_ct_seed3_3390532.pth"))
```

The files starting with ‘260320_’ were the files before submission, and the others starting with ‘261224_’ were the new ones for this revision. The dangling number at each file name is the loss value for each seed. Out of 16 different seeds, six seeds (seed 3, 5, 7, 99, 2005, and 2026) showed the cancer-immune colocalization, while others showed little cell type colocalization pattern around cancer cells. Five of the six seeds were showing the cell type colocalization between Macrophages_1 and Invasive_Tumor, while the other seed, the seed 2005, rather showed the cell type colocalization between Macrophages_1 and DCIS_1/DCIS_2. There was little difference in loss value between the six seeds with the cancer-immune colocalization and the others, but the one for our manuscript, the seed 3, showed the fourth lowest value similar to that of the seed 99, which also showed the colocalization between Macrophages_1 and DCIS_1/DCIS_2. The seeds 1234 and seed 23 had the lowest loss values to the degree of suspicion and didn’t show the immune-cancer colocalization pattern.
