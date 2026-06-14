$(document).ready(function () {
    $("#UponAIClick").hide();
    $("#UseAI").click(function () {
        $("#UponAIClick").toggle();
    });
});

function show_value(x) {
    document.getElementById("slider_value").innerHTML = x;
}
function show_value2(x) {
    document.getElementById("slider_value2").innerHTML = x;
}
function show_value3(x) {
    document.getElementById("slider_fontsize").innerHTML = x;
}
function show_value4(x) {
    document.getElementById("slider_skewText").innerHTML = x;
}

function ChangeFont(element) {
    var font = element.value;
    element.style.fontFamily = font;
    document.getElementById("comment").style.fontFamily = font;
}
