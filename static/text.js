const RES = (a, b, c, d, e) => `<table><tr><th>${a}</th><th>${b}</th></tr><tr><td>${c}</td><td>{base_accuracy:1}%</td></tr><tr><td>EfficientNet-B0</td><td>{accuracy:1}%</td></tr></table><table><tr><th>${d}</th><th>F1</th></tr><tr><td>${e}</td><td>{face_base_f1:1}%</td></tr><tr><td>YOLOv8n</td><td>{face_f1:1}%</td></tr></table>`;
const DATA = ["https://huggingface.co/datasets/Teen-Different/Facial-Expression", "https://huggingface.co/datasets/CUHK-CSE/wider_face", "https://github.com/ultralytics/ultralytics"];
const TEXT = {
en: {
  title: "What does the face say?", head: "What does the face say?", angry: "Anger", disgusted: "Disgust", fearful: "Fear", happy: "Joy", neutral: "Calm", sad: "Sadness", surprised: "Surprise",
  unsure: "Not sure.", tap: "Faces: {n}. Tap another one.", wrong: "A mistake. In the data it is {name}.", no_face: "I see no face here. Try a photo from the front, in the light.",
  line: "YOLOv8 finds the faces. EfficientNet-B0 names the emotion: {accuracy}% correct on {test} new faces, {base_accuracy}% for the simple way.",
  notes: [
    ["The problem", "<p>First find every face in the photo, then say what it shows. The mark is about the look of the face, not about what the person really feels.</p>"],
    ["Data", `<p>Emotions: <a href='${DATA[0]}'>FER2013</a> pictures, 48 × 48 pixels, 7 emotions. {train} faces for training, {test} for the test. The mirror is marked MIT, the pictures were collected from the web. The examples on this page are from the test.</p><p>Faces: <a href='${DATA[1]}'>WIDER FACE</a>, S. Yang and others, 2016, CC BY-NC-ND 4.0: only non-commercial use. {face_train} photos for training, {face_val} for the test.</p>`],
    ["How it works", `<p><a href='${DATA[2]}'>YOLOv8n</a> (Ultralytics, AGPL-3.0) puts a box around every face. I taught it only faces. Every face is cut out, made grey and small, as in the data. Then EfficientNet-B0 gives a chance to each of the 7 emotions.</p>`],
    ["Results", RES("Emotion, {test} faces", "Correct", "Pixels + logistic regression", "Finding faces, 300 photos", "Haar, the classic of 2001") + "<p>YOLO found {face_recall:0}% of the faces, Haar {face_base_recall:0}%. Many faces in this test are tiny, in a crowd.</p>"],
    ["Mistakes and limits", "<ul><li>3 answers of 10 are wrong. People often disagree about these small pictures too: fear looks like sadness, sadness like calm.</li><li>I did not measure it apart for different ages and skin colours. For some people the mistakes can be more frequent.</li><li>Do not use it to judge people: at work, at school or in court.</li><li>Your photo is not stored.</li></ul>"],
  ],
},
ru: {
  title: "Что говорит лицо?", head: "Что говорит лицо?", angry: "Злость", disgusted: "Отвращение", fearful: "Страх", happy: "Радость", neutral: "Спокойствие", sad: "Грусть", surprised: "Удивление",
  unsure: "Не уверен.", tap: "Лиц: {n}. Нажмите на другое.", wrong: "Ошибка. В данных это {name}.", no_face: "Не вижу лица. Попробуйте фото спереди и при свете.",
  line: "YOLOv8 находит лица. EfficientNet-B0 называет эмоцию: верно {accuracy}% из {test} новых лиц, простой способ {base_accuracy}%.",
  notes: [
    ["Задача", "<p>Сначала найти на фото каждое лицо, потом сказать, что оно выражает. Речь о том, как лицо выглядит, а не о том, что человек чувствует на самом деле.</p>"],
    ["Данные", `<p>Эмоции: картинки <a href='${DATA[0]}'>FER2013</a>, 48 × 48 точек, 7 эмоций. {train} лиц для обучения, {test} для проверки. Копия набора помечена MIT, сами картинки собраны в интернете. Примеры на странице — из проверки.</p><p>Лица: <a href='${DATA[1]}'>WIDER FACE</a>, S. Yang и другие, 2016, CC BY-NC-ND 4.0: только некоммерческое использование. {face_train} фото для обучения, {face_val} для проверки.</p>`],
    ["Как это работает", `<p><a href='${DATA[2]}'>YOLOv8n</a> (Ultralytics, AGPL-3.0) обводит каждое лицо рамкой. Я обучил её только на лицах. Лицо вырезается, становится серым и маленьким, как в данных. Потом EfficientNet-B0 даёт шанс каждой из 7 эмоций.</p>`],
    ["Результаты", RES("Эмоция, {test} лиц", "Верно", "Пиксели + логистическая регрессия", "Поиск лиц, 300 фото", "Haar, классика 2001 года") + "<p>YOLO нашла {face_recall:0}% лиц, Haar — {face_base_recall:0}%. Многие лица в этой проверке крошечные, в толпе.</p>"],
    ["Ошибки и границы", "<ul><li>3 ответа из 10 неверны. Люди тоже часто спорят об этих маленьких картинках: страх похож на грусть, грусть — на спокойствие.</li><li>Отдельно для разных возрастов и цвета кожи я не проверял. Для кого-то ошибок может быть больше.</li><li>Не судите по этому о людях: на работе, в школе, в суде.</li><li>Ваше фото не хранится.</li></ul>"],
  ],
},
uz: {
  title: "Yuz nima deydi?", head: "Yuz nima deydi?", angry: "Jahl", disgusted: "Jirkanish", fearful: "Qo'rquv", happy: "Quvonch", neutral: "Xotirjam", sad: "G'amgin", surprised: "Hayrat",
  unsure: "Ishonchim kam.", tap: "Yuzlar: {n}. Boshqasini bosing.", wrong: "Xato. Ma'lumotda: {name}.", no_face: "Yuz ko'rinmadi. Old tomondan, yorug'da olingan rasm bering.",
  line: "YOLOv8 yuzni topadi. EfficientNet-B0 hisni aytadi: {test} ta yangi yuzda {accuracy}% to'g'ri, oddiy usul {base_accuracy}%.",
  notes: [
    ["Muammo", "<p>Avval rasmdagi har bir yuzni topish, keyin u nimani ifodalashini aytish kerak. Gap yuzning ko'rinishi haqida, odam aslida nimani his qilayotgani haqida emas.</p>"],
    ["Ma'lumot", `<p>Hislar: <a href='${DATA[0]}'>FER2013</a> rasmlari, 48 × 48 nuqta, 7 xil his. O'rgatishga {train} ta, sinovga {test} ta yuz. Nusxasi MIT deb belgilangan, rasmlarning o'zi internetdan yig'ilgan. Sahifadagi misollar sinovdan olingan.</p><p>Yuzlar: <a href='${DATA[1]}'>WIDER FACE</a>, S. Yang va boshqalar, 2016, CC BY-NC-ND 4.0: faqat notijorat maqsadda. O'rgatishga {face_train} ta, sinovga {face_val} ta rasm.</p>`],
    ["Qanday ishlaydi", `<p><a href='${DATA[2]}'>YOLOv8n</a> (Ultralytics, AGPL-3.0) har bir yuzni ramkaga oladi. Men uni faqat yuzlarda o'rgatdim. Yuz qirqib olinadi, ma'lumotdagidek kulrang va kichik qilinadi. Keyin EfficientNet-B0 7 ta hisning har biriga ehtimol beradi.</p>`],
    ["Natija", RES("His, {test} ta yuz", "To'g'ri", "Piksellar + logistik regressiya", "Yuz topish, 300 ta rasm", "Haar, 2001-yil klassikasi") + "<p>YOLO yuzlarning {face_recall:0}% ini, Haar {face_base_recall:0}% ini topdi. Bu sinovda ko'p yuzlar olomon ichida, juda mayda.</p>"],
    ["Xatolar va chegaralar", "<ul><li>10 ta javobdan 3 tasi xato. Bunday mayda rasmlarda odamlar ham bahslashadi: qo'rquv g'amga, g'am xotirjamlikka o'xshaydi.</li><li>Har xil yosh va teri rangi uchun alohida o'lchamadim. Kimdadir xato ko'proq bo'lishi mumkin.</li><li>Ish, maktab yoki sudda odamga shunga qarab baho bermang.</li><li>Rasmingiz saqlanmaydi.</li></ul>"],
  ],
},
};
