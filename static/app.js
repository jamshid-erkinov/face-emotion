const EMOJI = { angry: "😠", disgusted: "🤢", fearful: "😨", happy: "😄", neutral: "😐", sad: "😢", surprised: "😲" };
let faces = [], chosen = 0, truth = null;
const clear = text => { $("#boxes").textContent = ""; $("#bars").textContent = ""; $("#say").textContent = text; };
const inside = ({ box: [x, y, w, h] }, p) => p.x > x && p.x < x + w && p.y > y && p.y < y + h;

function choose(i) {
  chosen = i;
  $$("#boxes button").forEach((b, k) => b.setAttribute("aria-pressed", k === i));
  const { emotions } = faces[i], [first] = emotions, real = truth?.find(p => inside(faces[i], p))?.true;
  const note = real && real !== first.name ? t("wrong", { name: t(real).toLowerCase() }) : first.score < .5 ? t("unsure") : faces.length > 1 ? t("tap", { n: faces.length }) : "";
  $("#say").innerHTML = `<b>${t(first.name)} ${num(100 * first.score)}%</b><small>${note}</small>`;
  $("#bars").innerHTML = emotions.map(e => `<p class="${e.score < .2 ? "low" : ""}" title="${t(e.name)}"><i style="--s:${e.score}"><em>${num(100 * e.score)}</em></i>${EMOJI[e.name]}</p>`).join("");
}
$("#boxes").onclick = e => { const i = $$("#boxes button").indexOf(e.target.closest("button")); if (i >= 0) choose(i); };
photos({
  picture: address => { clear(""); $("#photo").src = address; },
  wait: clear,
  answer(result, example) {
    const same = faces === result.faces;   // only the language has changed
    faces = result.faces; truth = example?.faces;
    if (!faces.length) return clear(t("no_face"));
    $("#boxes").innerHTML = faces.map(({ box, emotions }) => `<button type="button" aria-label="${t(emotions[0].name)}" style="left:${100 * box[0]}%;top:${100 * box[1]}%;width:${100 * box[2]}%;height:${100 * box[3]}%"><span>${EMOJI[emotions[0].name]}</span></button>`).join("");
    choose(same ? chosen : 0);
  },
});
