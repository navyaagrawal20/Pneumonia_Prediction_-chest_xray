import os
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np

def analyze_dataset():
    """Analyze the dataset structure and display sample images"""
    
    data_dir = 'data'
    splits = ['train', 'val', 'test']
    classes = ['NORMAL', 'PNEUMONIA']
    
    print("📊 Dataset Analysis")
    print("=" * 50)
    
    total_images = 0
    
    for split in splits:
        print(f"\n{split.upper()} SET:")
        split_total = 0
        
        for class_name in classes:
            class_path = os.path.join(data_dir, split, class_name)
            
            if os.path.exists(class_path):
                count = len([f for f in os.listdir(class_path) 
                           if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                print(f"  {class_name}: {count} images")
                split_total += count
            else:
                print(f"  {class_name}: Directory not found")
        
        print(f"  Total: {split_total} images")
        total_images += split_total
    
    print(f"\n📈 TOTAL DATASET: {total_images} images")
    
    # Display sample images
    display_sample_images()

def display_sample_images():
    """Display sample images from each class"""
    
    print("\n🖼️  Sample Images")
    print("=" * 50)
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle('Sample Chest X-Ray Images', fontsize=16, fontweight='bold')
    
    classes = ['NORMAL', 'PNEUMONIA']
    splits = ['train', 'val']
    
    for i, class_name in enumerate(classes):
        for j, split in enumerate(splits):
            class_path = os.path.join('data', split, class_name)
            
            if os.path.exists(class_path):
                # Get first few image files
                image_files = [f for f in os.listdir(class_path) 
                             if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                
                if image_files:
                    # Display first 2 images from each class/split combination
                    for k in range(min(2, len(image_files))):
                        img_path = os.path.join(class_path, image_files[k])
                        try:
                            img = Image.open(img_path)
                            img_array = np.array(img)
                            
                            ax = axes[i, j*2 + k]
                            ax.imshow(img_array, cmap='gray' if len(img_array.shape) == 2 else None)
                            ax.set_title(f'{class_name}\n({split})')
                            ax.axis('off')
                            
                        except Exception as e:
                            print(f"Error loading {img_path}: {e}")
                            ax = axes[i, j*2 + k]
                            ax.text(0.5, 0.5, 'Image\nLoad Error', 
                                   ha='center', va='center', transform=ax.transAxes)
                            ax.set_title(f'{class_name}\n({split})')
                            ax.axis('off')
            else:
                # Fill empty spaces if directory doesn't exist
                for k in range(2):
                    ax = axes[i, j*2 + k]
                    ax.text(0.5, 0.5, 'Directory\nNot Found', 
                           ha='center', va='center', transform=ax.transAxes)
                    ax.set_title(f'{class_name}\n({split})')
                    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('dataset_samples.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Sample images saved as 'dataset_samples.png'")

def check_image_properties():
    """Check properties of sample images"""
    
    print("\n🔍 Image Properties Analysis")
    print("=" * 50)
    
    sample_paths = []
    
    # Collect sample image paths
    for split in ['train', 'val', 'test']:
        for class_name in ['NORMAL', 'PNEUMONIA']:
            class_path = os.path.join('data', split, class_name)
            if os.path.exists(class_path):
                image_files = [f for f in os.listdir(class_path) 
                             if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                if image_files:
                    sample_paths.append(os.path.join(class_path, image_files[0]))
    
    if not sample_paths:
        print("No images found to analyze.")
        return
    
    sizes = []
    formats = []
    
    for i, img_path in enumerate(sample_paths[:10]):  # Analyze first 10 images
        try:
            with Image.open(img_path) as img:
                sizes.append(img.size)
                formats.append(img.format)
                print(f"Image {i+1}: {img.size} pixels, {img.format} format, {img.mode} mode")
        except Exception as e:
            print(f"Error analyzing {img_path}: {e}")
    
    if sizes:
        unique_sizes = list(set(sizes))
        unique_formats = list(set(formats))
        
        print(f"\nUnique sizes found: {len(unique_sizes)}")
        for size in unique_sizes[:5]:  # Show first 5 unique sizes
            print(f"  {size[0]}x{size[1]}")
        
        print(f"\nImage formats: {unique_formats}")

def main():
    """Main function to run dataset analysis"""
    
    print("🫁 Pneumonia Detection Dataset Analysis")
    print("=" * 60)
    
    # Check if data directory exists
    if not os.path.exists('data'):
        print("❌ Data directory not found!")
        print("Please ensure the dataset is placed in the 'data' folder.")
        return
    
    try:
        analyze_dataset()
        check_image_properties()
        
        print("\n✅ Dataset analysis completed!")
        print("\nNext steps:")
        print("1. Run: python src/train_model.py (to train the model)")
        print("2. Run: python app.py (to start Flask web app)")
        print("3. Run: streamlit run streamlit_app.py (to start Streamlit app)")
        
    except Exception as e:
        print(f"❌ Error during analysis: {e}")

if __name__ == "__main__":
    main()