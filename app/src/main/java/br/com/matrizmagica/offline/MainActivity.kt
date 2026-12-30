package br.com.matrizmagica.offline

import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
import android.view.ViewGroup
import android.widget.*
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.ComponentActivity
import com.chaquo.python.Python
import com.chaquo.python.android.AndroidPlatform
import java.io.File
import java.util.concurrent.Executors

class MainActivity : ComponentActivity() {
    private val worker = Executors.newSingleThreadExecutor()
    private var selectedImage: Uri? = null
    private var generatedPes: File? = null
    private lateinit var status: TextView
    private lateinit var preview: ImageView
    private lateinit var widthInput: EditText
    private lateinit var heightInput: EditText
    private lateinit var colorsInput: EditText
    private lateinit var spacingInput: EditText
    private lateinit var outline: CheckBox
    private lateinit var generateButton: Button
    private lateinit var saveButton: Button

    private val pickImage = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        selectedImage = uri
        status.text = if (uri == null) "Nenhuma imagem selecionada." else "Imagem selecionada. Ajuste a matriz e toque em Gerar."
    }
    private val savePes = registerForActivityResult(ActivityResultContracts.CreateDocument("application/octet-stream")) { uri ->
        if (uri != null) copyPesTo(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (!Python.isStarted()) Python.start(AndroidPlatform(this))
        buildScreen()
    }

    private fun buildScreen() {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(36, 36, 36, 36)
        }
        val title = TextView(this).apply {
            text = "🪡 Matriz Mágica"
            textSize = 26f
        }
        root.addView(title)
        root.addView(TextView(this).apply {
            text = "Versão Android Offline · Brother PE560L"
            textSize = 14f
        })
        root.addView(Button(this).apply {
            text = "Escolher imagem da galeria"
            setOnClickListener { pickImage.launch("image/*") }
        })
        widthInput = field(root, "Largura máxima (cm)", "10")
        heightInput = field(root, "Altura máxima (cm)", "10")
        colorsInput = field(root, "Quantidade de cores (2 a 16)", "7")
        spacingInput = field(root, "Espaçamento (mm)", "0.40")
        outline = CheckBox(this).apply {
            text = "Contornar detalhes"
            isChecked = true
        }
        root.addView(outline)
        generateButton = Button(this).apply {
            text = "Gerar matriz PES"
            setOnClickListener { generate() }
        }
        root.addView(generateButton)
        status = TextView(this).apply {
            text = "Escolha uma imagem para começar."
            textSize = 15f
            setPadding(0, 18, 0, 18)
        }
        root.addView(status)
        preview = ImageView(this).apply {
            adjustViewBounds = true
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f
            )
        }
        root.addView(preview)
        saveButton = Button(this).apply {
            text = "Salvar arquivo PES"
            isEnabled = false
            setOnClickListener { savePes.launch("matriz-magica.pes") }
        }
        root.addView(saveButton)
        setContentView(ScrollView(this).apply { addView(root) })
    }

    private fun field(parent: LinearLayout, label: String, value: String): EditText {
        parent.addView(TextView(this).apply { text = label })
        return EditText(this).apply {
            setText(value)
            inputType = android.text.InputType.TYPE_CLASS_NUMBER or
                android.text.InputType.TYPE_NUMBER_FLAG_DECIMAL
            parent.addView(this)
        }
    }

    private fun generate() {
        val uri = selectedImage
        if (uri == null) {
            status.text = "Primeiro escolha uma imagem."
            return
        }
        val width = widthInput.text.toString().toDoubleOrNull() ?: 10.0
        val height = heightInput.text.toString().toDoubleOrNull() ?: 10.0
        val colors = colorsInput.text.toString().toIntOrNull() ?: 7
        val spacing = spacingInput.text.toString().toDoubleOrNull() ?: 0.40
        val includeOutline = outline.isChecked
        if (width !in 1.0..10.0 || height !in 1.0..10.0 || colors !in 2..16 || spacing !in 0.30..0.70) {
            status.text = "Confira: tamanho 1–10 cm, cores 2–16 e espaçamento 0,30–0,70 mm."
            return
        }
        generateButton.isEnabled = false
        status.text = "Preparando a imagem e gerando os pontos no celular..."
        worker.execute {
            try {
                val input = File(cacheDir, "entrada_matriz")
                contentResolver.openInputStream(uri).use { source ->
                    requireNotNull(source) { "Não foi possível abrir a imagem." }.copyTo(input.outputStream())
                }
                val pes = File(cacheDir, "matriz-magica.pes")
                val png = File(cacheDir, "previa-matriz.png")
                val module = Python.getInstance().getModule("digitizer")
                val summary = module.callAttr(
                    "generate", input.absolutePath, pes.absolutePath, png.absolutePath,
                    width, height, colors, spacing, includeOutline
                )
                runOnUiThread {
                    generatedPes = pes
                    preview.setImageBitmap(BitmapFactory.decodeFile(png.absolutePath))
                    status.text = "Matriz criada! $summary\nToque em Salvar PES para abrir/compartilhar no Artspira."
                    saveButton.isEnabled = true
                    generateButton.isEnabled = true
                }
            } catch (e: Exception) {
                runOnUiThread {
                    status.text = "Não foi possível gerar: ${e.message ?: "erro inesperado"}"
                    generateButton.isEnabled = true
                }
            }
        }
    }

    private fun copyPesTo(uri: Uri) {
        val file = generatedPes ?: return
        try {
            contentResolver.openOutputStream(uri)?.use { output -> file.inputStream().use { it.copyTo(output) } }
            status.text = "Arquivo PES salvo. Abra o arquivo ou compartilhe com o Artspira."
        } catch (e: Exception) {
            status.text = "Falha ao salvar o PES: ${e.message}"
        }
    }
}
