// W3C HTML Canvas 2D Context WebIDL slice for Worker 9C (graphics_host bundle).

enum CanvasFillRule {
  "nonzero",
  "evenodd"
};

enum CanvasLineCap {
  "butt",
  "round",
  "square"
};

enum CanvasLineJoin {
  "round",
  "bevel",
  "miter"
};

enum CanvasTextAlign {
  "start",
  "end",
  "left",
  "right",
  "center"
};

enum CanvasTextBaseline {
  "top",
  "hanging",
  "middle",
  "alphabetic",
  "ideographic",
  "bottom"
};

enum PredefinedColorSpace {
  "srgb",
  "display-p3"
};

dictionary CanvasRenderingContext2DSettings {
  boolean alpha = true;
  boolean desynchronized = false;
  PredefinedColorSpace colorSpace = "srgb";
  boolean willReadFrequently = false;
};

dictionary ImageDataSettings {
  PredefinedColorSpace colorSpace = "srgb";
};

dictionary DOMMatrix2DInit {
  unrestricted double a;
  unrestricted double b;
  unrestricted double c;
  unrestricted double d;
  unrestricted double e;
  unrestricted double f;
  unrestricted double m11;
  unrestricted double m12;
  unrestricted double m21;
  unrestricted double m22;
  unrestricted double m41;
  unrestricted double m42;
};

interface CanvasGradient {
  undefined addColorStop(double offset, DOMString color);
};

interface CanvasPattern {
  undefined setTransform(optional DOMMatrix2DInit transform = {});
};

interface TextMetrics {
  readonly attribute double width;
  readonly attribute double actualBoundingBoxLeft;
  readonly attribute double actualBoundingBoxRight;
  readonly attribute double fontBoundingBoxAscent;
  readonly attribute double fontBoundingBoxDescent;
  readonly attribute double actualBoundingBoxAscent;
  readonly attribute double actualBoundingBoxDescent;
};

interface ImageData {
  constructor(unsigned long sw, unsigned long sh, optional ImageDataSettings settings = {});
  constructor(Uint8ClampedArray data, unsigned long sw, optional unsigned long sh, optional ImageDataSettings settings = {});
  readonly attribute unsigned long width;
  readonly attribute unsigned long height;
  readonly attribute Uint8ClampedArray data;
  readonly attribute PredefinedColorSpace colorSpace;
};

interface Path2D {
  constructor(optional (Path2D or DOMString) path);
  undefined addPath(Path2D path, optional DOMMatrix2DInit transform = {});
  undefined closePath();
  undefined moveTo(unrestricted double x, unrestricted double y);
  undefined lineTo(unrestricted double x, unrestricted double y);
  undefined quadraticCurveTo(unrestricted double cpx, unrestricted double cpy, unrestricted double x, unrestricted double y);
  undefined bezierCurveTo(unrestricted double cp1x, unrestricted double cp1y, unrestricted double cp2x, unrestricted double cp2y, unrestricted double x, unrestricted double y);
  undefined arcTo(unrestricted double x1, unrestricted double y1, unrestricted double x2, unrestricted double y2, unrestricted double radius);
  undefined rect(unrestricted double x, unrestricted double y, unrestricted double w, unrestricted double h);
  undefined roundRect(unrestricted double x, unrestricted double y, unrestricted double w, unrestricted double h, optional (unrestricted double or sequence<unrestricted double>) radii = 0);
  undefined arc(unrestricted double x, unrestricted double y, unrestricted double radius, unrestricted double startAngle, unrestricted double endAngle, optional boolean counterclockwise = false);
  undefined ellipse(unrestricted double x, unrestricted double y, unrestricted double radiusX, unrestricted double radiusY, unrestricted double rotation, unrestricted double startAngle, unrestricted double endAngle, optional boolean counterclockwise = false);
};

interface CanvasRenderingContext2D {
  readonly attribute object? canvas;
  attribute (DOMString or CanvasGradient or CanvasPattern) fillStyle;
  attribute (DOMString or CanvasGradient or CanvasPattern) strokeStyle;
  attribute unrestricted double globalAlpha;
  attribute DOMString globalCompositeOperation;
  attribute unrestricted double lineWidth;
  attribute DOMString lineCap;
  attribute DOMString lineJoin;
  attribute unrestricted double miterLimit;
  attribute unrestricted double lineDashOffset;
  attribute DOMString font;
  attribute DOMString textAlign;
  attribute DOMString textBaseline;
  attribute unrestricted double shadowBlur;
  attribute DOMString shadowColor;
  attribute unrestricted double shadowOffsetX;
  attribute unrestricted double shadowOffsetY;
  attribute boolean imageSmoothingEnabled;

  undefined save();
  undefined restore();
  undefined reset();
  boolean isContextLost();

  undefined scale(unrestricted double x, unrestricted double y);
  undefined rotate(unrestricted double angle);
  undefined translate(unrestricted double x, unrestricted double y);
  undefined transform(unrestricted double a, unrestricted double b, unrestricted double c, unrestricted double d, unrestricted double e, unrestricted double f);
  undefined setTransform(unrestricted double a, unrestricted double b, unrestricted double c, unrestricted double d, unrestricted double e, unrestricted double f);
  undefined resetTransform();

  undefined clearRect(unrestricted double x, unrestricted double y, unrestricted double w, unrestricted double h);
  undefined fillRect(unrestricted double x, unrestricted double y, unrestricted double w, unrestricted double h);
  undefined strokeRect(unrestricted double x, unrestricted double y, unrestricted double w, unrestricted double h);

  undefined beginPath();
  undefined closePath();
  undefined moveTo(unrestricted double x, unrestricted double y);
  undefined lineTo(unrestricted double x, unrestricted double y);
  undefined quadraticCurveTo(unrestricted double cpx, unrestricted double cpy, unrestricted double x, unrestricted double y);
  undefined bezierCurveTo(unrestricted double cp1x, unrestricted double cp1y, unrestricted double cp2x, unrestricted double cp2y, unrestricted double x, unrestricted double y);
  undefined arcTo(unrestricted double x1, unrestricted double y1, unrestricted double x2, unrestricted double y2, unrestricted double radius);
  undefined rect(unrestricted double x, unrestricted double y, unrestricted double w, unrestricted double h);
  undefined roundRect(unrestricted double x, unrestricted double y, unrestricted double w, unrestricted double h, optional (unrestricted double or sequence<unrestricted double>) radii = 0);
  undefined arc(unrestricted double x, unrestricted double y, unrestricted double radius, unrestricted double startAngle, unrestricted double endAngle, optional boolean counterclockwise = false);
  undefined ellipse(unrestricted double x, unrestricted double y, unrestricted double radiusX, unrestricted double radiusY, unrestricted double rotation, unrestricted double startAngle, unrestricted double endAngle, optional boolean counterclockwise = false);

  undefined fill(optional CanvasFillRule fillRule = "nonzero");
  undefined stroke();
  undefined clip(optional CanvasFillRule fillRule = "nonzero");
  boolean isPointInPath(unrestricted double x, unrestricted double y, optional CanvasFillRule fillRule = "nonzero");
  boolean isPointInStroke(unrestricted double x, unrestricted double y);

  undefined setLineDash(sequence<unrestricted double> segments);
  sequence<unrestricted double> getLineDash();

  undefined fillText(DOMString text, unrestricted double x, unrestricted double y, optional unrestricted double maxWidth);
  undefined strokeText(DOMString text, unrestricted double x, unrestricted double y, optional unrestricted double maxWidth);
  TextMetrics measureText(DOMString text);

  ImageData createImageData(long sw, long sh, optional ImageDataSettings settings = {});
  ImageData getImageData(long sx, long sy, long sw, long sh, optional ImageDataSettings settings = {});
  undefined putImageData(ImageData imagedata, long dx, long dy);

  CanvasGradient createLinearGradient(double x0, double y0, double x1, double y1);
  CanvasGradient createRadialGradient(double x0, double y0, double r0, double x1, double y1, double r1);
  CanvasPattern? createPattern(object image, DOMString repetition);

  undefined drawImage(object image, unrestricted double dx, unrestricted double dy);
};
