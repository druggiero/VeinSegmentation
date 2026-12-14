# VeinSegmentation
## U-Nets for Maize Leaf Vein and Compartment Segmentation + Interpretability Analyses

 Code, training sets, and models for preprint: "Functional clustering of U-Net filters as an explanatory method for segmentation models of maize leaves and vasculature".

DOCUMENTATION IN PROGRESS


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
    
- #### Interpretability:
  - ##### Activation Mapping and Activation Maximization
      - ActivationMapping.py: (Vein Model)  Outputs images from filter activation maps from Vein Model
      - CompartmentActivationMapping.py: (Compartment Model)  Outputs images of filter activation maps from Compartment Model
      - DeepFeatureVisualiation.py: (Vein Model)  Generates visualizations using Activation Maximization for Vein Model
      - CompartmentDeepFeatureVisualization.py: (Compartment Model)  Generates visualization using Activation Maximization for Compartment Model
  - ##### Clustering of Filter Embeddings
      - Interpretation/Clustering/Vein/AutoencoderTraining.py: (Vein Model)  Trains Convolutional Auto-encoder on Vein Model filter activation maps. Outputs filter embeddings.
      - Interpretation/Clustering/Vein/umap_embeddings.py: (Vein Model)
      - Interpretation/Clustering/Vein/
      - Interpretation/Clustering/Compartment/AutoencoderTraining.py: (Compartment Model)  Trains Convolutional Auto-encoder on Compartment Model filter activation maps. Outputs filter embeddings.
      - Interpretation/Clustering/ClusterAnalysis.r:  Outputs plots/stats for analyzing clusters
  - ##### GradCAM
      - GradCAM.py: (Vein Model)
      - GradCAMCombos.py: 
      - CompartmentGradCAM.py: (Compartment Model)
      - CompartmentGradCAMCombos.py
