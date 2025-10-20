using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.ComponentModel;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices.WindowsRuntime;
using System.Threading.Tasks;
using Microsoft.UI;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Controls.Primitives;
using Microsoft.UI.Xaml.Data;
using Microsoft.UI.Xaml.Input;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Media.Imaging;
using Microsoft.UI.Xaml.Navigation;
using Microsoft.UI.Xaml.Shapes;
using Windows.Foundation;
using Windows.Foundation.Collections;
using Windows.Media.Capture;
using Windows.Media.Capture.Frames;
using Windows.Media.MediaProperties;
using Windows.Graphics.Imaging;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

// To learn more about WinUI, the WinUI project structure,
// and more about our project templates, see: http://aka.ms/winui-project-info.

namespace MoodCalc
{
    /// <summary>
    /// An empty window that can be used on its own or navigated to within a Frame.
    /// </summary>
    public sealed partial class MainWindow : Window
    {
        private MediaCapture? _mediaCapture;
        private MediaFrameReader? _frameReader;
        private WriteableBitmap? _bitmap;
        private int _squareSize = 0;
        private InferenceSession? _session;
        private DateTime _lastInferenceTime = DateTime.MinValue;
        private readonly TimeSpan _inferenceInterval = TimeSpan.FromMilliseconds(250); // 4 fps
        private DateTime _lastOverallMoodUpdate = DateTime.MinValue;
        private readonly TimeSpan _overallMoodUpdateInterval = TimeSpan.FromSeconds(3);
        private List<float[]> _recentPredictions = new List<float[]>();
        private Queue<float> _happyHistory = new Queue<float>();
        private Queue<float> _sadHistory = new Queue<float>();
        private Queue<float> _neutralHistory = new Queue<float>();
        private Queue<float> _surpriseHistory = new Queue<float>();
        private const int GRAPH_HISTORY_LENGTH = 40; // 10 seconds at 4fps
        private string _currentDominantMood = "";
        private DateTime _moodStartTime = DateTime.MinValue;

        public MainWindow()
        {
            InitializeComponent();

            // Set window icon
            string iconPath = System.IO.Path.Combine(AppContext.BaseDirectory, "Images", "SmileyIcon.ico");
            this.AppWindow.SetIcon(iconPath);

            this.Activated += MainWindow_Activated;
        }

        private async void MainWindow_Activated(object sender, WindowActivatedEventArgs e)
        {
            if (e.WindowActivationState != WindowActivationState.Deactivated && _mediaCapture == null)
            {
                this.Activated -= MainWindow_Activated;
                UpdateStatus("Starting initialization...");
                await InitializeOnnxModelAsync();
                await InitializeCameraAsync();
            }
        }

        private void UpdateStatus(string message)
        {
            System.Diagnostics.Debug.WriteLine($"STATUS: {message}");
        }

        private async Task InitializeOnnxModelAsync()
        {
            try
            {
                UpdateStatus("Loading ONNX model...");
                string modelPath = System.IO.Path.Combine(AppContext.BaseDirectory, "App_Data", "model6.onnx");
                _session = new InferenceSession(modelPath);
                UpdateStatus("ONNX model loaded successfully");
            }
            catch (Exception ex)
            {
                UpdateStatus($"ERROR loading model: {ex.Message}");
                System.Diagnostics.Debug.WriteLine($"MODEL ERROR: {ex}");
                await ShowErrorDialogAsync($"Failed to load ONNX model: {ex.Message}");
            }
        }

        private float[] ResizeAndConvertToGrayscale(SoftwareBitmap sourceBitmap, int targetSize)
        {
            int sourceWidth = sourceBitmap.PixelWidth;
            int sourceHeight = sourceBitmap.PixelHeight;
            byte[] sourcePixels = new byte[sourceWidth * sourceHeight * 4];
            sourceBitmap.CopyToBuffer(sourcePixels.AsBuffer());

            float[] output = new float[targetSize * targetSize];
            float scaleX = (float)sourceWidth / targetSize;
            float scaleY = (float)sourceHeight / targetSize;

            // Bilinear interpolation (matches TensorFlow's default)
            for (int y = 0; y < targetSize; y++)
            {
                for (int x = 0; x < targetSize; x++)
                {
                    float srcX = (x + 0.5f) * scaleX - 0.5f;
                    float srcY = (y + 0.5f) * scaleY - 0.5f;

                    int x0 = (int)Math.Floor(srcX);
                    int y0 = (int)Math.Floor(srcY);
                    int x1 = Math.Min(x0 + 1, sourceWidth - 1);
                    int y1 = Math.Min(y0 + 1, sourceHeight - 1);
                    x0 = Math.Max(x0, 0);
                    y0 = Math.Max(y0, 0);

                    float fx = srcX - x0;
                    float fy = srcY - y0;

                    // Get 4 corner pixels
                    int offset00 = (y0 * sourceWidth + x0) * 4;
                    int offset10 = (y0 * sourceWidth + x1) * 4;
                    int offset01 = (y1 * sourceWidth + x0) * 4;
                    int offset11 = (y1 * sourceWidth + x1) * 4;

                    // Interpolate for each channel, then convert to grayscale
                    float r =
                        sourcePixels[offset00 + 2] * (1 - fx) * (1 - fy) +
                        sourcePixels[offset10 + 2] * fx * (1 - fy) +
                        sourcePixels[offset01 + 2] * (1 - fx) * fy +
                        sourcePixels[offset11 + 2] * fx * fy;

                    float g =
                        sourcePixels[offset00 + 1] * (1 - fx) * (1 - fy) +
                        sourcePixels[offset10 + 1] * fx * (1 - fy) +
                        sourcePixels[offset01 + 1] * (1 - fx) * fy +
                        sourcePixels[offset11 + 1] * fx * fy;

                    float b =
                        sourcePixels[offset00] * (1 - fx) * (1 - fy) +
                        sourcePixels[offset10] * fx * (1 - fy) +
                        sourcePixels[offset01] * (1 - fx) * fy +
                        sourcePixels[offset11] * fx * fy;

                    float gray = (0.299f * r + 0.587f * g + 0.114f * b) / 255.0f;
                    output[y * targetSize + x] = gray;
                }
            }

            return output;
        }

        private async Task InitializeCameraAsync()
        {
            try
            {
                UpdateStatus("Creating MediaCapture...");
                _mediaCapture = new MediaCapture();

                var settings = new MediaCaptureInitializationSettings
                {
                    StreamingCaptureMode = StreamingCaptureMode.Video
                };

                UpdateStatus("Initializing camera...");
                await _mediaCapture.InitializeAsync(settings);

                UpdateStatus($"Camera initialized. Found {_mediaCapture.FrameSources.Count} frame sources");

                // Find a color video frame source
                var frameSource = _mediaCapture.FrameSources.FirstOrDefault(
                    source => source.Value.Info.SourceKind == MediaFrameSourceKind.Color).Value;

                if (frameSource == null)
                {
                    UpdateStatus("ERROR: No frame source found!");
                    await ShowErrorDialogAsync("No suitable camera frame source found.");
                    return;
                }

                UpdateStatus($"Frame source found: {frameSource.Info.Id}");

                _frameReader = await _mediaCapture.CreateFrameReaderAsync(frameSource);
                _frameReader.FrameArrived += FrameReader_FrameArrived;
                var status = await _frameReader.StartAsync();

                UpdateStatus($"Frame reader started: {status}. Waiting for frames...");
            }
            catch (UnauthorizedAccessException)
            {
                UpdateStatus("ERROR: Camera access denied!");
                await ShowErrorDialogAsync("Camera access was denied. Please grant camera permissions in Windows Settings.");
            }
            catch (Exception ex)
            {
                UpdateStatus($"ERROR: {ex.Message}");
                System.Diagnostics.Debug.WriteLine($"EXCEPTION: {ex}");
                await ShowErrorDialogAsync($"Failed to initialize camera: {ex.Message}");
            }
        }

        private async void FrameReader_FrameArrived(MediaFrameReader sender, MediaFrameArrivedEventArgs args)
        {
            var frame = sender.TryAcquireLatestFrame();

            if (frame == null)
            {
                System.Diagnostics.Debug.WriteLine("FRAME: Frame is null");
                return;
            }

            if (frame.VideoMediaFrame == null)
            {
                System.Diagnostics.Debug.WriteLine("FRAME: VideoMediaFrame is null");
                return;
            }

            SoftwareBitmap? softwareBitmap = null;

            // Try to get SoftwareBitmap first
            if (frame.VideoMediaFrame.SoftwareBitmap != null)
            {
                softwareBitmap = frame.VideoMediaFrame.SoftwareBitmap;
                System.Diagnostics.Debug.WriteLine($"FRAME: Got SoftwareBitmap {softwareBitmap.PixelWidth}x{softwareBitmap.PixelHeight}");
            }
            // Otherwise try to get from Direct3DSurface
            else if (frame.VideoMediaFrame.Direct3DSurface != null)
            {
                System.Diagnostics.Debug.WriteLine("FRAME: Got Direct3DSurface, converting to SoftwareBitmap");
                try
                {
                    softwareBitmap = await SoftwareBitmap.CreateCopyFromSurfaceAsync(frame.VideoMediaFrame.Direct3DSurface);
                    System.Diagnostics.Debug.WriteLine($"FRAME: Converted to SoftwareBitmap {softwareBitmap.PixelWidth}x{softwareBitmap.PixelHeight}");
                }
                catch (Exception ex)
                {
                    System.Diagnostics.Debug.WriteLine($"FRAME ERROR: Failed to convert Direct3DSurface: {ex.Message}");
                    return;
                }
            }
            else
            {
                System.Diagnostics.Debug.WriteLine("FRAME: No SoftwareBitmap or Direct3DSurface available");
                return;
            }

            if (softwareBitmap != null)
            {
                // Convert to BGRA8 format if needed
                SoftwareBitmap convertedBitmap = softwareBitmap;
                if (softwareBitmap.BitmapPixelFormat != BitmapPixelFormat.Bgra8 ||
                    softwareBitmap.BitmapAlphaMode != BitmapAlphaMode.Premultiplied)
                {
                    convertedBitmap = SoftwareBitmap.Convert(softwareBitmap, BitmapPixelFormat.Bgra8, BitmapAlphaMode.Premultiplied);
                }

                // Calculate center square crop
                int width = convertedBitmap.PixelWidth;
                int height = convertedBitmap.PixelHeight;
                int squareSize = Math.Min(width, height);
                int offsetX = (width - squareSize) / 2;
                int offsetY = (height - squareSize) / 2;

                // Create square cropped bitmap
                var croppedBitmap = new SoftwareBitmap(BitmapPixelFormat.Bgra8, squareSize, squareSize, BitmapAlphaMode.Premultiplied);

                // Copy pixels row by row from center of source to cropped bitmap
                byte[] sourcePixels = new byte[width * height * 4];
                byte[] croppedPixels = new byte[squareSize * squareSize * 4];

                convertedBitmap.CopyToBuffer(sourcePixels.AsBuffer());

                for (int y = 0; y < squareSize; y++)
                {
                    int srcOffset = ((y + offsetY) * width + offsetX) * 4;
                    int dstOffset = y * squareSize * 4;
                    Array.Copy(sourcePixels, srcOffset, croppedPixels, dstOffset, squareSize * 4);
                }

                croppedBitmap.CopyFromBuffer(croppedPixels.AsBuffer());

                // Run inference at throttled rate
                DateTime now = DateTime.Now;
                if (_session != null && (now - _lastInferenceTime) >= _inferenceInterval)
                {
                    _lastInferenceTime = now;
                    // Create a copy for inference to avoid disposal issues
                    var bitmapCopy = SoftwareBitmap.Copy(croppedBitmap);
                    _ = Task.Run(() =>
                    {
                        RunInference(bitmapCopy);
                        bitmapCopy.Dispose();
                    });
                }

                DispatcherQueue.TryEnqueue(Microsoft.UI.Dispatching.DispatcherQueuePriority.Normal, () =>
                {
                    try
                    {
                        if (_bitmap == null || _bitmap.PixelWidth != squareSize || _bitmap.PixelHeight != squareSize)
                        {
                            _bitmap = new WriteableBitmap(squareSize, squareSize);
                            CameraPreview.Source = _bitmap;
                            CameraContainer.Width = squareSize;
                            CameraContainer.Height = squareSize;
                            _squareSize = squareSize;
                            UpdateStatus($"Camera active: {squareSize}x{squareSize}");
                        }

                        // Direct copy
                        croppedBitmap.CopyToBuffer(_bitmap.PixelBuffer);
                        _bitmap.Invalidate();

                        croppedBitmap.Dispose();
                        if (convertedBitmap != softwareBitmap)
                        {
                            convertedBitmap.Dispose();
                        }
                    }
                    catch (Exception ex)
                    {
                        System.Diagnostics.Debug.WriteLine($"UI ERROR: {ex.Message}");
                        UpdateStatus($"UI Error: {ex.Message}");
                    }
                });
            }
        }

        private void RunInference(SoftwareBitmap bitmap)
        {
            try
            {
                // Resize to 48x48 and convert to grayscale
                float[] inputData = ResizeAndConvertToGrayscale(bitmap, 48);

                // Create input tensor (batch_size=1, height=48, width=48, channels=1)
                // Model expects [1, 48, 48, 1] where dimensions are [batch, height, width, channels]
                var inputTensor = new DenseTensor<float>(new[] { 1, 48, 48, 1 });
                for (int y = 0; y < 48; y++)
                {
                    for (int x = 0; x < 48; x++)
                    {
                        inputTensor[0, y, x, 0] = inputData[y * 48 + x];
                    }
                }

                // Create input for ONNX
                var inputs = new List<NamedOnnxValue>
                {
                    NamedOnnxValue.CreateFromTensor("input", inputTensor)
                };

                // Run inference
                using var results = _session!.Run(inputs);
                var output = results.FirstOrDefault()?.AsEnumerable<float>().ToArray();

                if (output != null && output.Length == 4)
                {
                    // Apply softmax to convert logits to probabilities
                    float[] probabilities = Softmax(output);

                    // Debug: Log raw output and probabilities
                    System.Diagnostics.Debug.WriteLine($"Raw output: [{output[0]:F4}, {output[1]:F4}, {output[2]:F4}, {output[3]:F4}]");
                    System.Diagnostics.Debug.WriteLine($"Probabilities: Happy={probabilities[0]:F4}, Sad={probabilities[1]:F4}, Surprise={probabilities[2]:F4}, Neutral={probabilities[3]:F4}");

                    // Update UI with graphs and assistant text
                    DispatcherQueue.TryEnqueue(Microsoft.UI.Dispatching.DispatcherQueuePriority.Normal, () =>
                    {
                        // Add to history queues
                        _happyHistory.Enqueue(probabilities[0]);
                        _sadHistory.Enqueue(probabilities[1]);
                        _neutralHistory.Enqueue(probabilities[3]);
                        _surpriseHistory.Enqueue(probabilities[2]);

                        if (_happyHistory.Count > GRAPH_HISTORY_LENGTH)
                        {
                            _happyHistory.Dequeue();
                            _sadHistory.Dequeue();
                            _neutralHistory.Dequeue();
                            _surpriseHistory.Dequeue();
                        }

                        // Draw graphs
                        DrawGraph(HappyGraph, _happyHistory, Colors.DeepPink);
                        DrawGraph(SadGraph, _sadHistory, Colors.DodgerBlue);
                        DrawGraph(NeutralGraph, _neutralHistory, Colors.Gray);
                        DrawGraph(SurpriseGraph, _surpriseHistory, Colors.Gold);

                        // Store recent predictions for overall mood calculation
                        _recentPredictions.Add((float[])probabilities.Clone());
                        if (_recentPredictions.Count > 12) // Keep last 3 seconds worth at 4fps
                        {
                            _recentPredictions.RemoveAt(0);
                        }

                        // Update overall mood every 3 seconds
                        DateTime now = DateTime.Now;
                        if ((now - _lastOverallMoodUpdate) >= _overallMoodUpdateInterval)
                        {
                            _lastOverallMoodUpdate = now;
                            UpdateOverallMood();
                        }
                    });
                }
            }
            catch (Exception ex)
            {
                System.Diagnostics.Debug.WriteLine($"INFERENCE ERROR: {ex.Message}");
            }
        }

        private float[] Softmax(float[] values)
        {
            float max = values.Max();
            float[] exp = values.Select(v => (float)Math.Exp(v - max)).ToArray();
            float sum = exp.Sum();
            return exp.Select(e => e / sum).ToArray();
        }

        private void DrawGraph(Canvas canvas, Queue<float> data, Windows.UI.Color color)
        {
            canvas.Children.Clear();

            if (data.Count < 2) return;

            double width = canvas.ActualWidth > 0 ? canvas.ActualWidth : 110;
            double height = canvas.ActualHeight > 0 ? canvas.ActualHeight : 80;
            var dataArray = data.ToArray();
            double xStep = width / (GRAPH_HISTORY_LENGTH - 1);

            var polyline = new Polyline
            {
                Stroke = new SolidColorBrush(color),
                StrokeThickness = 2
            };

            for (int i = 0; i < dataArray.Length; i++)
            {
                double x = i * xStep;
                double y = height - (dataArray[i] * height);
                polyline.Points.Add(new Windows.Foundation.Point(x, y));
            }

            canvas.Children.Add(polyline);
        }

        private void UpdateOverallMood()
        {
            if (_recentPredictions.Count == 0)
            {
                OverallMoodText.Text = "Detecting...";
                return;
            }

            // Average the recent predictions
            float[] avgProbs = new float[4];
            foreach (var pred in _recentPredictions)
            {
                for (int i = 0; i < 4; i++)
                {
                    avgProbs[i] += pred[i];
                }
            }

            for (int i = 0; i < 4; i++)
            {
                avgProbs[i] /= _recentPredictions.Count;
            }

            // Find dominant emotion
            string[] emotions = { "Happy", "Sad", "Surprise", "Neutral" };
            int maxIndex = 0;
            for (int i = 1; i < avgProbs.Length; i++)
            {
                if (avgProbs[i] > avgProbs[maxIndex])
                    maxIndex = i;
            }

            string newMood = emotions[maxIndex];
            OverallMoodText.Text = newMood;

            // Track mood duration for assistant advice
            if (newMood != _currentDominantMood)
            {
                _currentDominantMood = newMood;
                _moodStartTime = DateTime.Now;
                AssistantMessage.Text = "Steady as she goes";
            }
            else
            {
                TimeSpan moodDuration = DateTime.Now - _moodStartTime;
                if (moodDuration.TotalSeconds >= 3)
                {
                    AssistantMessage.Text = _currentDominantMood switch
                    {
                        "Sad" => "Your losing them; tell a joke.",
                        "Happy" => "Your doing great; keep it up!",
                        "Neutral" => "Your boring them.",
                        "Surprise" => "Walk back what you just said.",
                        _ => "Steady as she goes"
                    };
                }
            }
        }

        private async Task ShowErrorDialogAsync(string message)
        {
            var dialog = new ContentDialog
            {
                Title = "Camera Error",
                Content = message,
                CloseButtonText = "OK",
                XamlRoot = this.Content.XamlRoot
            };

            await dialog.ShowAsync();
        }
    }
}
