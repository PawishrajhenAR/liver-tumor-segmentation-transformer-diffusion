# Liver Tumor Segmentation Web Application

A Flask-based web application for liver tumor segmentation using advanced U-Net architecture with attention mechanisms.

## Features

- **Modern UI**: Minimalistic design with Google Fonts (EB Garamond, Figtree, Spectral)
- **Image Upload**: Support for PNG, JPG, JPEG, and NIfTI files
- **Ground Truth Comparison**: Optional ground truth mask upload for performance evaluation
- **Visualization**: Comprehensive visualization showing original image, predictions, and overlays
- **Performance Metrics**: Dice coefficient calculation for liver and tumor segmentation
- **Responsive Design**: Works on desktop and mobile devices

## Model Architecture

- **Input**: 256x256x3 CT images
- **Output**: 3-class segmentation (background, liver, tumor)
- **Architecture**: Enhanced U-Net with attention mechanisms
- **Parameters**: 31,756,971 trainable parameters
- **Loss Function**: Combined weighted cross-entropy, Dice loss, focal loss, and boundary loss

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Required Packages

- Flask - Web framework
- TensorFlow - Deep learning framework
- NumPy - Numerical computing
- OpenCV - Image processing
- Matplotlib - Visualization
- Pillow - Image handling
- Nibabel - NIfTI file support
- Werkzeug - WSGI utilities

## Usage

### Start the Application

```bash
python simple_app.py
```

The application will be available at `http://localhost:5000`

### Using the Web Interface

1. **Upload CT Image**: Click the upload area or drag and drop a CT image file
2. **Optional Ground Truth**: Upload a ground truth segmentation mask for comparison
3. **Analyze**: Click "Analyze Image" to process the image
4. **View Results**: See the segmentation results with visualization and metrics

### Supported File Formats

- **Images**: PNG, JPG, JPEG
- **Medical Images**: NIfTI (.nii, .nii.gz)

## Model Files

The application expects one of these model files in the root directory:
- `best_dice.keras` - Best performing model by Dice coefficient
- `final_model.keras` - Final trained model

## API Endpoints

### Health Check
```
GET /health
```
Returns application status and model availability.

### Image Upload
```
POST /upload
```
Upload image file and optional ground truth for segmentation analysis.

## Troubleshooting

### TensorFlow Issues

If you encounter TensorFlow compatibility issues:

1. **TensorShape Error**: The application includes fallback handling for TensorShape compatibility
2. **Model Loading**: The application will run in demo mode if the model cannot be loaded
3. **Dependencies**: Ensure all required packages are installed correctly

### Common Issues

1. **Model Not Found**: Ensure `best_dice.keras` or `final_model.keras` is in the root directory
2. **Memory Issues**: Large images may require more RAM - try smaller images first
3. **File Upload**: Check file size limits (16MB max) and supported formats

## Demo Mode

If the model cannot be loaded, the application runs in demo mode with:
- Sample segmentation visualization
- Basic image preprocessing
- UI functionality without AI predictions

## Development

### Project Structure

```
finalliverweb/
├── app.py                 # Main Flask application
├── simple_app.py          # Simplified version with better error handling
├── templates/
│   └── index.html        # Web interface template
├── requirements.txt       # Python dependencies
├── best_dice.keras       # Trained model (best performance)
├── final_model.keras     # Trained model (final version)
├── test_model.py         # Model testing script
└── README.md             # This file
```

### Testing

Run the model test script:
```bash
python test_model.py
```

This will verify:
- Model loading capability
- Basic prediction functionality
- Image preprocessing pipeline

## Performance

### Expected Metrics

- **Liver Dice**: > 0.90 (Excellent)
- **Tumor Dice**: > 0.80 (Excellent)
- **Mean Dice**: > 0.85 (Excellent)

### Model Performance

Based on validation results:
- Average Liver Dice: ~0.89
- Average Tumor Dice: ~0.78
- Average Mean Dice: ~0.84

## License

This project is for educational and research purposes.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## Support

For issues and questions:
1. Check the troubleshooting section
2. Verify all dependencies are installed
3. Test with the provided test script
4. Check the console output for error messages
