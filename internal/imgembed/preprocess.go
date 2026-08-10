package imgembed

import (
	"fmt"
	"image"
	"image/color"
	"image/draw"
	_ "image/gif"
	_ "image/jpeg"
	_ "image/png"
	"os"
)

const (
	imgSize   = 224
	channels  = 3
	tensorLen = channels * imgSize * imgSize // 150528
)

// SigLIP normalization constants (ImageNet-style, range [-1, 1]).
var (
	normMean = [3]float64{0.5, 0.5, 0.5}
	normStd  = [3]float64{0.5, 0.5, 0.5}
)

// LoadAndPreprocess loads an image from path, resizes to 224x224, and
// returns a float32 tensor of length 150528 (3×224×224) in CHW format,
// normalized to [-1, 1].
func LoadAndPreprocess(path string) ([]float32, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open %s: %w", path, err)
	}
	defer f.Close()

	img, _, err := image.Decode(f)
	if err != nil {
		return nil, fmt.Errorf("decode %s: %w", path, err)
	}

	return PreprocessImage(img), nil
}

// PreprocessImage converts an already-loaded image to a SigLIP-ready tensor.
func PreprocessImage(img image.Image) []float32 {
	bounds := img.Bounds()
	srcW := bounds.Dx()
	srcH := bounds.Dy()

	// Resize using nearest-neighbor (simple, no external deps).
	// For production quality, swap to bilinear/bicubic later.
	resized := resizeNearest(img, srcW, srcH, imgSize, imgSize)

	// Convert to float32 CHW tensor, normalized to [-1, 1].
	tensor := make([]float32, tensorLen)
	for y := 0; y < imgSize; y++ {
		for x := 0; x < imgSize; x++ {
			r, g, b, _ := resized.At(x+bounds.Min.X, y+bounds.Min.Y).RGBA()
			// RGBA() returns [0, 65535]; convert to [0, 1].
			rf := float64(r) / 65535.0
			gf := float64(g) / 65535.0
			bf := float64(b) / 65535.0
			// Normalize: (pixel - mean) / std → range [-1, 1].
			rf = (rf - normMean[0]) / normStd[0]
			gf = (gf - normMean[1]) / normStd[1]
			bf = (bf - normMean[2]) / normStd[2]
			// CHW layout: channel-first.
			tensor[0*imgSize*imgSize+y*imgSize+x] = float32(rf)
			tensor[1*imgSize*imgSize+y*imgSize+x] = float32(gf)
			tensor[2*imgSize*imgSize+y*imgSize+x] = float32(bf)
		}
	}
	return tensor
}

// resizeNearest performs nearest-neighbor resize from srcW×srcH to dstW×dstH.
func resizeNearest(src image.Image, srcW, srcH, dstW, dstH int) image.Image {
	dst := image.NewRGBA(image.Rect(0, 0, dstW, dstH))
	srcBounds := src.Bounds()
	for y := 0; y < dstH; y++ {
		srcY := y * srcH / dstH
		for x := 0; x < dstW; x++ {
			srcX := x * srcW / dstW
			c := src.At(srcBounds.Min.X+srcX, srcBounds.Min.Y+srcY)
			dst.Set(x, y, c)
		}
	}
	return dst
}

// SyntheticImage creates a solid-color 224×224 RGB image for testing.
func SyntheticImage(r, g, b uint8) image.Image {
	img := image.NewRGBA(image.Rect(0, 0, imgSize, imgSize))
	draw.Draw(img, img.Bounds(), &image.Uniform{color.RGBA{r, g, b, 255}}, image.Point{}, draw.Src)
	return img
}
