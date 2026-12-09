(function () {
  try {
    var stored = localStorage.getItem("qwen_theme");
    var useDark = stored ? stored !== "light" : true;
    document.documentElement.classList.toggle("dark", useDark);
  } catch (e) {
    document.documentElement.classList.add("dark");
  }
})();
