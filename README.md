# VeinSegmentation
## U-Nets for Maize Leaf Vein and Compartment Segmentation + Interpretability Analyses

 Code, training sets, and models for preprint: "Functional clustering of U-Net filters as an explanatory method for segmentation models of maize leaves and vasculature".


 ### Summary of Codebase:
 
- #### Dataset Preparation:
  - PatchExtraction.py: (Vein Dataset)  Breaks full sized vein-annotated leaf images into non-overlapping 700x700 patches (at 75% scale).
    <p align="center">
    <img src="DocumentationImages/patchExtraction.png" alt="Alt Text" height="200">
    </p>

  - Dataset.py: (Vein Dataset) Defines SegmentationDataset class used by Train.py during data loading. 
  
  - CompartmentDataset.py: (Compartment Dataset): Defines CompartmentDataset class called by CompartmentTrain.py during data loading. Will also produce 'Small' versions of any fullsized leaf/compartment pairs if they do not already exist.
  
- #### Model Training:
  - Train.py: (Vein Model)  Calls Trainer class (Trainer.py) to train Vein Model.
  - CompartmentTrain.py: (Compartment Model)   Calls Trainer class (Trainer.py) to train Compartment Model.
- #### Inference:
  - Infer.py: (Vein and Compartment Model)  Will deploy both the Compartment and Vein Models on same leaf image, generating Compartment and stitched Vein Masks. 
    
