This is a remark regarding the stochasticity of COMPOSITION. For this, I’ve uploaded the outputs of COMPOSITION with 5 different seeds for the breast cancer Xenium data, and you can open them using: 

```python
hid_dim=128; num_topics=32; n_celltypes=20
model = VGAE(ProdLDAEncoder(data.num_features, hid_dim, num_topics))
model.load_state_dict(torch.load("260320_model_seed3_3390532.pth"))
model_ff = FFPredict(num_topics, n_celltypes)
model_ff.load_state_dict(torch.load("260320_model_ff_seed3_3390532.pth"))
model_ct = VAE(data.num_features, hid_dim, 1, num_categories=n_celltypes)
model_ct.load_state_dict(torch.load("260320_model_ct_seed3_3390532.pth"))
```

The dangling number of the file name indicates the loss value of it. Of the five random seeds tested, three (seeds 3, 4, and 5) achieved the lowest loss values and successfully captured the colocalization between Macrophages_1 and Invasive_Tumor.
