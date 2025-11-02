"""
Test script to demonstrate enhanced Grad-CAM visualization
"""

import os
from src.gradcam_visualization import GradCAMVisualizer

def main():
    print("="*60)
    print("Enhanced Grad-CAM Visualization Test")
    print("="*60)
    
    # Initialize visualizer
    model_path = 'models/pneumonia_cnn_best.h5'
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}")
        return
    
    print(f"\n✅ Loading model from {model_path}...")
    visualizer = GradCAMVisualizer(model_path)
    
    # Test with NORMAL image
    normal_dir = 'data/test/NORMAL'
    pneumonia_dir = 'data/test/PNEUMONIA'
    
    print("\n" + "="*60)
    print("Testing with NORMAL X-ray")
    print("="*60)
    
    if os.path.exists(normal_dir):
        normal_images = [f for f in os.listdir(normal_dir) 
                        if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if normal_images:
            normal_path = os.path.join(normal_dir, normal_images[0])
            print(f"\n📁 Analyzing: {normal_path}")
            result = visualizer.visualize_prediction(
                normal_path,
                save_path='gradcam_normal_enhanced.png',
                show_plot=False
            )
            if result:
                print(f"\n✅ Prediction: {result['prediction']}")
                print(f"   Confidence: {result['confidence']:.2%}")
                print(f"   Heatmap Stats:")
                print(f"     - Max: {result['heatmap_stats']['max']:.3f}")
                print(f"     - Mean: {result['heatmap_stats']['mean']:.3f}")
                print(f"     - Std: {result['heatmap_stats']['std']:.3f}")
    
    print("\n" + "="*60)
    print("Testing with PNEUMONIA X-ray")
    print("="*60)
    
    if os.path.exists(pneumonia_dir):
        pneumonia_images = [f for f in os.listdir(pneumonia_dir) 
                           if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if pneumonia_images:
            pneumonia_path = os.path.join(pneumonia_dir, pneumonia_images[0])
            print(f"\n📁 Analyzing: {pneumonia_path}")
            result = visualizer.visualize_prediction(
                pneumonia_path,
                save_path='gradcam_pneumonia_enhanced.png',
                show_plot=False
            )
            if result:
                print(f"\n✅ Prediction: {result['prediction']}")
                print(f"   Confidence: {result['confidence']:.2%}")
                print(f"   Heatmap Stats:")
                print(f"     - Max: {result['heatmap_stats']['max']:.3f}")
                print(f"     - Mean: {result['heatmap_stats']['mean']:.3f}")
                print(f"     - Std: {result['heatmap_stats']['std']:.3f}")
    
    print("\n" + "="*60)
    print("✅ Enhanced Grad-CAM test complete!")
    print("📊 Check generated PNG files for results")
    print("="*60)

if __name__ == "__main__":
    main()
