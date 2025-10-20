using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices.WindowsRuntime;
using System.Text;
using System.Threading.Tasks;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Windows.Graphics.Imaging;
using Windows.Storage;
using Windows.Storage.Streams;

namespace MoodCalc
{
    public class TestOnnxInference
    {
        private static readonly string[] EMOTIONS = { "happy", "sad", "surprise", "neutral" };

        public static async Task<string> RunTest()
        {
            var output = new StringBuilder();
            try
            {
                output.AppendLine("=".PadRight(70, '='));
                output.AppendLine("Testing ONNX Inference on Test Images");
                output.AppendLine("=".PadRight(70, '='));

                // Load model
                string modelPath = Path.Combine(AppContext.BaseDirectory, "App_Data", "model6.onnx");
                var session = new InferenceSession(modelPath);
                output.AppendLine($"Model loaded: {modelPath}");

                // Check first image dimensions
                var firstImagePath = Directory.GetFiles(Path.Combine(AppContext.BaseDirectory, "TestImages", "happy"), "*.jpg").FirstOrDefault();
                if (firstImagePath != null)
                {
                    var testFile = await StorageFile.GetFileFromPathAsync(firstImagePath);
                    using var testStream = await testFile.OpenAsync(FileAccessMode.Read);
                    var testDecoder = await BitmapDecoder.CreateAsync(testStream);
                    output.AppendLine($"Test image dimensions: {testDecoder.PixelWidth}x{testDecoder.PixelHeight}");
                }

                // Process each emotion folder
                int totalCorrect = 0;
                int totalImages = 0;
                var classResults = new Dictionary<string, (int correct, int total)>();

                foreach (var emotion in EMOTIONS)
                {
                    string folderPath = Path.Combine(AppContext.BaseDirectory, "TestImages", emotion);
                    if (!Directory.Exists(folderPath))
                    {
                        output.AppendLine($"Folder not found: {folderPath}");
                        continue;
                    }

                    var imageFiles = Directory.GetFiles(folderPath, "*.jpg").OrderBy(f => f).ToArray();
                    int emotionCorrect = 0;
                    int emotionIndex = 0;

                    output.AppendLine($"\nProcessing {emotion} ({imageFiles.Length} images)...");

                    foreach (var imagePath in imageFiles)
                    {
                        var result = await ProcessImage(imagePath, session);
                        bool correct = result.predictedEmotion.Equals(emotion, StringComparison.OrdinalIgnoreCase);

                        if (correct) emotionCorrect++;
                        totalImages++;
                        emotionIndex++;

                        // Print first 5 and all incorrect
                        if (emotionIndex <= 5 || !correct)
                        {
                            string mark = correct ? "✓" : "✗";
                            string probs = $"H:{result.probabilities[0]:F3} S:{result.probabilities[1]:F3} Su:{result.probabilities[2]:F3} N:{result.probabilities[3]:F3}";
                            output.AppendLine($"  {Path.GetFileName(imagePath)}: {result.predictedEmotion} {mark} ({probs})");
                        }
                    }

                    totalCorrect += emotionCorrect;
                    classResults[emotion] = (emotionCorrect, imageFiles.Length);
                }

                // Print summary
                output.AppendLine("\n" + "=".PadRight(70, '='));
                output.AppendLine("Results Summary");
                output.AppendLine("=".PadRight(70, '='));
                output.AppendLine($"C# ONNX Test Accuracy: {(double)totalCorrect / totalImages:F4} ({totalCorrect}/{totalImages})");
                output.AppendLine("\nPer-class accuracy:");
                foreach (var emotion in EMOTIONS)
                {
                    if (classResults.ContainsKey(emotion))
                    {
                        var (correct, total) = classResults[emotion];
                        output.AppendLine($"  {emotion}: {(double)correct / total:F4} ({correct}/{total} samples)");
                    }
                }
                output.AppendLine("=".PadRight(70, '='));
            }
            catch (Exception ex)
            {
                output.AppendLine($"ERROR: {ex.Message}");
                output.AppendLine(ex.StackTrace);
            }

            return output.ToString();
        }

        private static async System.Threading.Tasks.Task<(string predictedEmotion, float[] probabilities)> ProcessImage(
            string imagePath, InferenceSession session)
        {
            // Load image
            var file = await StorageFile.GetFileFromPathAsync(imagePath);
            using var stream = await file.OpenAsync(FileAccessMode.Read);
            var decoder = await BitmapDecoder.CreateAsync(stream);

            // Load as Gray8 if possible, otherwise BGRA8
            SoftwareBitmap bitmap;
            if (decoder.BitmapPixelFormat == BitmapPixelFormat.Gray8)
            {
                bitmap = await decoder.GetSoftwareBitmapAsync(BitmapPixelFormat.Gray8, BitmapAlphaMode.Straight);
            }
            else
            {
                bitmap = await decoder.GetSoftwareBitmapAsync(BitmapPixelFormat.Bgra8, BitmapAlphaMode.Premultiplied);
            }

            // Convert to grayscale and resize to 48x48
            float[] inputData = ResizeAndConvertToGrayscale(bitmap, 48);

            // Create tensor [1, 48, 48, 1]
            var inputTensor = new DenseTensor<float>(new[] { 1, 48, 48, 1 });
            for (int y = 0; y < 48; y++)
            {
                for (int x = 0; x < 48; x++)
                {
                    inputTensor[0, y, x, 0] = inputData[y * 48 + x];
                }
            }

            // Run inference
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("input", inputTensor)
            };

            using var results = session.Run(inputs);
            var output = results.FirstOrDefault()?.AsEnumerable<float>().ToArray();

            // Apply softmax
            float[] probabilities = Softmax(output ?? new float[4]);

            // Get predicted emotion
            int maxIndex = 0;
            for (int i = 1; i < probabilities.Length; i++)
            {
                if (probabilities[i] > probabilities[maxIndex])
                    maxIndex = i;
            }

            bitmap.Dispose();
            return (EMOTIONS[maxIndex], probabilities);
        }

        private static float[] ResizeAndConvertToGrayscale(SoftwareBitmap sourceBitmap, int targetSize)
        {
            int sourceWidth = sourceBitmap.PixelWidth;
            int sourceHeight = sourceBitmap.PixelHeight;
            float[] output = new float[targetSize * targetSize];

            // Handle grayscale images (already single channel)
            if (sourceBitmap.BitmapPixelFormat == BitmapPixelFormat.Gray8)
            {
                byte[] sourcePixels = new byte[sourceWidth * sourceHeight];
                sourceBitmap.CopyToBuffer(sourcePixels.AsBuffer());

                // If already 48x48, just normalize
                if (sourceWidth == targetSize && sourceHeight == targetSize)
                {
                    for (int i = 0; i < sourcePixels.Length; i++)
                    {
                        output[i] = sourcePixels[i] / 255.0f;
                    }
                }
                else
                {
                    // Bilinear interpolation for grayscale
                    float grayScaleX = (float)sourceWidth / targetSize;
                    float grayScaleY = (float)sourceHeight / targetSize;

                    for (int y = 0; y < targetSize; y++)
                    {
                        for (int x = 0; x < targetSize; x++)
                        {
                            float srcX = (x + 0.5f) * grayScaleX - 0.5f;
                            float srcY = (y + 0.5f) * grayScaleY - 0.5f;

                            int x0 = (int)Math.Floor(srcX);
                            int y0 = (int)Math.Floor(srcY);
                            int x1 = Math.Min(x0 + 1, sourceWidth - 1);
                            int y1 = Math.Min(y0 + 1, sourceHeight - 1);
                            x0 = Math.Max(x0, 0);
                            y0 = Math.Max(y0, 0);

                            float fx = srcX - x0;
                            float fy = srcY - y0;

                            float gray =
                                sourcePixels[y0 * sourceWidth + x0] * (1 - fx) * (1 - fy) +
                                sourcePixels[y0 * sourceWidth + x1] * fx * (1 - fy) +
                                sourcePixels[y1 * sourceWidth + x0] * (1 - fx) * fy +
                                sourcePixels[y1 * sourceWidth + x1] * fx * fy;

                            output[y * targetSize + x] = gray / 255.0f;
                        }
                    }
                }
                return output;
            }

            // Handle BGRA images
            byte[] bgraPixels = new byte[sourceWidth * sourceHeight * 4];
            sourceBitmap.CopyToBuffer(bgraPixels.AsBuffer());

            float bgraScaleX = (float)sourceWidth / targetSize;
            float bgraScaleY = (float)sourceHeight / targetSize;

            // Bilinear interpolation (matches TensorFlow's default)
            for (int y = 0; y < targetSize; y++)
            {
                for (int x = 0; x < targetSize; x++)
                {
                    float srcX = (x + 0.5f) * bgraScaleX - 0.5f;
                    float srcY = (y + 0.5f) * bgraScaleY - 0.5f;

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
                        bgraPixels[offset00 + 2] * (1 - fx) * (1 - fy) +
                        bgraPixels[offset10 + 2] * fx * (1 - fy) +
                        bgraPixels[offset01 + 2] * (1 - fx) * fy +
                        bgraPixels[offset11 + 2] * fx * fy;

                    float g =
                        bgraPixels[offset00 + 1] * (1 - fx) * (1 - fy) +
                        bgraPixels[offset10 + 1] * fx * (1 - fy) +
                        bgraPixels[offset01 + 1] * (1 - fx) * fy +
                        bgraPixels[offset11 + 1] * fx * fy;

                    float b =
                        bgraPixels[offset00] * (1 - fx) * (1 - fy) +
                        bgraPixels[offset10] * fx * (1 - fy) +
                        bgraPixels[offset01] * (1 - fx) * fy +
                        bgraPixels[offset11] * fx * fy;

                    float gray = (0.299f * r + 0.587f * g + 0.114f * b) / 255.0f;
                    output[y * targetSize + x] = gray;
                }
            }

            return output;
        }

        private static float[] Softmax(float[] values)
        {
            float max = values.Max();
            float[] exp = values.Select(v => (float)Math.Exp(v - max)).ToArray();
            float sum = exp.Sum();
            return exp.Select(e => e / sum).ToArray();
        }
    }
}
