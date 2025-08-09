import numpy as np
from matplotlib import pyplot as plt
import napari
pth = "../dataset/PrediPet/multimodal/ACRIN/images/001_19600102_T1.npy"
pth = "./fedGAT_output/ep500/class_0.npy"
f = np.load(pth)
brain_volume= np.swapaxes(f,0,1)
brain_volume = f[0:100,0,:,:]
viewer = napari.view_image(brain_volume)
napari.run()
# img = f[:,50,:]
# plt.imshow(img)
# plt.show()
