package com.dents

import android.Manifest
import android.graphics.Color
import android.os.Bundle
import android.view.Gravity
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.widget.Button
import android.widget.FrameLayout
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import java.util.concurrent.Executors
import kotlin.math.*

const val NB_DENTS = 13

class MainActivity : ComponentActivity() {
    private lateinit var tv: TextView
    private lateinit var pv: PreviewView
    private var camera: Camera? = null
    private var torch = false
    private var last = 0L

    override fun onCreate(s: Bundle?) {
        super.onCreate(s)
        OpenCVLoader.initLocal()
        pv = PreviewView(this)
        tv = TextView(this).apply {
            textSize = 30f; setTextColor(Color.WHITE); gravity = Gravity.CENTER
            setBackgroundColor(Color.DKGRAY); setPadding(24, 48, 24, 24); text = "..."
        }
        val btn = Button(this).apply {
            text = "FLASH"
            setOnClickListener { torch = !torch; camera?.cameraControl?.enableTorch(torch) }
        }
        val root = FrameLayout(this)
        root.addView(pv, FrameLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))
        root.addView(tv, FrameLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT, Gravity.TOP))
        root.addView(btn, FrameLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT,
            Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL).apply { bottomMargin = 150 })
        setContentView(root)
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { if (it) start() }
            .launch(Manifest.permission.CAMERA)
    }

    private fun start() {
        val f = ProcessCameraProvider.getInstance(this)
        f.addListener({
            val prov = f.get()
            val preview = Preview.Builder().build().also { it.setSurfaceProvider(pv.surfaceProvider) }
            val ana = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888).build()
            ana.setAnalyzer(Executors.newSingleThreadExecutor()) { img ->
                val now = System.currentTimeMillis()
                if (now - last > 300) {
                    last = now
                    val m = Mat()
                    Utils.bitmapToMat(img.toBitmap(), m)
                    Imgproc.cvtColor(m, m, Imgproc.COLOR_RGBA2RGB)
                    if (m.cols() > 480) Imgproc.resize(m, m, Size(480.0, 480.0 * m.rows() / m.cols()))
                    val (res, n) = analyser(m)
                    runOnUiThread {
                        tv.text = if (res == "RIEN") "RIEN" else "$res ($n dents)"
                        tv.setBackgroundColor(when (res) {
                            "BONNE" -> Color.rgb(0, 140, 0)
                            "MAUVAISE" -> Color.rgb(190, 0, 0)
                            else -> Color.DKGRAY
                        })
                    }
                }
                img.close()
            }
            prov.unbindAll()
            camera = prov.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, ana)
            camera?.cameraControl?.enableTorch(torch)
        }, ContextCompat.getMainExecutor(this))
    }
}

fun percentile(v: DoubleArray, p: Double): Double {
    val s = v.sortedArray()
    val pos = p / 100 * (s.size - 1)
    val lo = floor(pos).toInt(); val hi = ceil(pos).toInt()
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)
}

// Port fidèle de analyser() ; entrée : Mat RGB
fun analyser(img: Mat): Pair<String, Int> {
    val hsv = Mat()
    Imgproc.cvtColor(img, hsv, Imgproc.COLOR_RGB2HSV)
    val masque = Mat()
    Core.inRange(hsv, Scalar(95.0, 110.0, 30.0), Scalar(135.0, 255.0, 255.0), masque)
    Imgproc.morphologyEx(masque, masque, Imgproc.MORPH_CLOSE, Mat.ones(5, 5, CvType.CV_8U))
    val cnts = ArrayList<MatOfPoint>()
    Imgproc.findContours(masque.clone(), cnts, Mat(), Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_NONE)
    if (cnts.isEmpty()) return "RIEN" to 0
    val c = cnts.maxByOrNull { Imgproc.contourArea(it) }!!
    if (Imgproc.contourArea(c) < 0.02 * masque.total()) return "RIEN" to 0
    val plein = Mat.zeros(masque.size(), CvType.CV_8U)
    Imgproc.drawContours(plein, listOf(c), -1, Scalar(255.0), -1)
    val mo = Imgproc.moments(plein, true)
    val cx = mo.m10 / mo.m00; val cy = mo.m01 / mo.m00
    val w = plein.cols(); val h = plein.rows()
    val buf = ByteArray(w * h); plein.get(0, 0, buf)
    val rmax = hypot(h.toDouble(), w.toDouble()).toInt()
    var rayon = DoubleArray(360) { a ->
        val ang = 2 * PI * a / 360
        val ca = cos(ang); val sa = sin(ang)
        var res = 0
        for (r in 0 until rmax) {
            val x = (cx + ca * r).toInt().coerceIn(0, w - 1)
            val y = (cy + sa * r).toInt().coerceIn(0, h - 1)
            if (buf[y * w + x].toInt() == 0) { res = r; break }
        }
        res.toDouble()
    }
    val bas = percentile(rayon, 5.0); val haut = percentile(rayon, 95.0)
    val sHaut = bas + 0.6 * (haut - bas); val sBas = bas + 0.4 * (haut - bas)
    val k = rayon.indices.minByOrNull { rayon[it] }!!
    rayon = DoubleArray(360) { rayon[(it + k) % 360] }
    var dents = 0; var dedans = false; var debut = 0
    val largeurs = ArrayList<Int>()
    val seq = rayon + rayon[0]
    for (i in seq.indices) {
        val v = seq[i]
        if (!dedans && v > sHaut) { dedans = true; debut = i; dents++ }
        else if (dedans && v < sBas) { dedans = false; largeurs.add(i - debut) }
    }
    var regulier = false
    if (largeurs.isNotEmpty()) {
        val s = largeurs.sorted(); val n = s.size
        val med = if (n % 2 == 1) s[n / 2].toDouble() else (s[n / 2 - 1] + s[n / 2]) / 2.0
        regulier = s.last() < 1.8 * med
    }
    return (if (dents == NB_DENTS && regulier) "BONNE" else "MAUVAISE") to dents
}
