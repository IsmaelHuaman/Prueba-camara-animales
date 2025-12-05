const MODEL_URL = 'animal_model_tfjs/model.json'; 
const DB_URL = 'database_animals.json'; 
const IMG_SIZE = 224; 

let model = null;
let animalDB = []; 
let currentStream = null;
let isFrontCamera = false; 
let isPredicting = false;

const video = document.getElementById('webcam');
const resultLabel = document.getElementById('result-label');
const confidenceLabel = document.getElementById('confidence-label');
const scientificLabel = document.getElementById('scientific-label');
const infoText = document.getElementById('info-text');
const switchBtn = document.getElementById('switch-camera-btn');

// --- 1. INICIALIZACIÓN ---
async function init() {
    try {
        console.log("Iniciando app...");
        
        // Carga en paralelo del Modelo y la Base de Datos JSON
        model = await tf.loadLayersModel(MODEL_URL);
        const res = await fetch(DB_URL);
        animalDB = await res.json();
        
        console.log(`Cargados ${animalDB.length} animales.`);
        startCamera();
        
        switchBtn.addEventListener('click', () => {
            isFrontCamera = !isFrontCamera;
            startCamera();
        });

    } catch (error) {
        console.error("Error al iniciar:", error);
        resultLabel.innerText = "Error";
        infoText.innerText = "No se pudo cargar los archivos necesarios.";
    }
}

// --- 2. GESTIÓN DE CÁMARA ---
async function startCamera() {
    if (currentStream) {
        currentStream.getTracks().forEach(track => track.stop());
    }

    const constraints = {
        audio: false,
        video: {
            facingMode: isFrontCamera ? 'user' : 'environment',
            width: { ideal: 640 }, 
            height: { ideal: 640 } 
        }
    };

    try {
        currentStream = await navigator.mediaDevices.getUserMedia(constraints);
        video.srcObject = currentStream;
        
        // Aplicamos efecto espejo (flip) solo si es la cámara frontal
        video.style.transform = isFrontCamera ? "scaleX(-1)" : "scaleX(1)";

        video.onloadedmetadata = () => {
            video.play();
            if (!isPredicting) {
                isPredicting = true;
                predictLoop();
            }
        };
    } catch (err) {
        console.error("Error cámara:", err);
        alert("Permite el acceso a la cámara.");
    }
}

// --- 3. BUCLE DE PREDICCIÓN ---
async function predictLoop() {
    if (!model || video.readyState !== 4) {
        requestAnimationFrame(predictLoop);
        return;
    }

    // tf.tidy limpia automáticamente los tensores intermedios para evitar fugas de memoria
    const predictionData = tf.tidy(() => {
        let img = tf.browser.fromPixels(video);
        img = tf.image.resizeBilinear(img, [IMG_SIZE, IMG_SIZE]);
        const batch = img.expandDims(0);
        
        return model.predict(batch.toFloat()); 
    });

    const probabilities = await predictionData.data();
    predictionData.dispose();

    let maxIndex = 0;
    let maxProb = 0;

    for (let i = 0; i < probabilities.length; i++) {
        if (probabilities[i] > maxProb) {
            maxProb = probabilities[i];
            maxIndex = i;
        }
    }

    updateUI(maxIndex, maxProb);
    requestAnimationFrame(predictLoop);
}

// --- 4. ACTUALIZAR UI ---
function updateUI(classIndex, probability) {
    const animalData = animalDB[classIndex];

    if (probability > 0.50) { 
        if (animalData) {
            const nombreEn = animalData.nombre_en.charAt(0).toUpperCase() + animalData.nombre_en.slice(1);
            
            resultLabel.innerText = `${animalData.nombre_es} (${nombreEn})`;
            resultLabel.style.color = "#4CAF50";
            
            scientificLabel.innerText = animalData.cientifico;
            infoText.innerText = animalData.info;
            
            const percentage = Math.round(probability * 100);
            confidenceLabel.innerText = `${percentage}%`;
        }
    } else {
        resultLabel.innerText = "Escaneando...";
        resultLabel.style.color = "#FFC107";
        scientificLabel.innerText = "";
        infoText.innerText = "Acerca la cámara para identificar.";
        confidenceLabel.innerText = "--%";
    }
}

init();