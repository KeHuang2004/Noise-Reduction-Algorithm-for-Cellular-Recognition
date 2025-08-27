import tifffile
import numpy as np
from pathlib import Path
from careamics import CAREamist
import matplotlib.pyplot as plt
import torch # Import torch to set precision

def main():
    # Recommended by the warning message to improve performance on RTX 40 series
    torch.set_float32_matmul_precision('high')

    input_path = r"D:\Desktop\西浦SURF\project\深度学习智能降噪算法研究\input\threshold.tif"
    model_path = r"D:\Desktop\西浦SURF\project\深度学习智能降噪算法研究\denoised-model\checkpoint\n2v_histology_dapi_full.ckpt"
    
    # Load the original image for display
    original_image = tifffile.imread(input_path)

    # Load the model from checkpoint
    careamist = CAREamist(model_path)
    
    # Perform prediction
    print("Denoising in progress...")
    prediction = careamist.predict(
        source=input_path,
        data_type="tiff",
        axes="YX",
        tile_size=(256, 256),
        tile_overlap=(32, 32)
    )
    
    # Ensure prediction is a single numpy array
    if isinstance(prediction, list):
        prediction = prediction[0]
    
    # Create output directory if it doesn't exist
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    
    # Determine output path
    output_path = output_dir / (Path(input_path).stem + "_denoised.tif")
    
    # Save the prediction as TIFF. tifffile can handle the (1, H, W) shape.
    tifffile.imwrite(output_path, prediction.astype(np.float32))
    
    print(f"Denoised image saved to: {output_path}")

    # ---- FIX IS HERE ----
    # Squeeze the array to a 2D shape for matplotlib display
    prediction_for_display = np.squeeze(prediction)

    # Display both images
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    # Display the original image on the left
    axes[0].imshow(original_image, cmap='gray')
    axes[0].set_title('Original Input Image')
    axes[0].axis('off')

    # Display the squeezed denoised image on the right
    axes[1].imshow(prediction_for_display, cmap='gray')
    axes[1].set_title('Denoised Output Image')
    axes[1].axis('off')

    # Show the plot window
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()