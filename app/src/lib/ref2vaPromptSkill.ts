export function buildRef2vaGuidancePrompt({
  guidance,
  duration,
  width,
  height,
}: {
  guidance: string;
  duration: number;
  width: number;
  height: number;
}) {
  const aspect = width === height ? "1:1 方形" : width < height ? "9:16 竖屏" : "16:9 横屏";
  const seconds = Number.isInteger(duration) ? String(duration) : duration.toFixed(1);

  return [
    `${seconds}秒，${aspect}，单一连续镜头，真实自然摄影质感。`,
    "严格使用 <Picture 1> 作为第一帧、主体身份和场景锚点；保持人物或主体的外观、服装、比例、构图、镜头视角、光线与背景空间连续一致。",
    `动作与叙事指引：${guidance.trim()}`,
    "动作从参考图姿态自然开始，幅度克制且符合物理规律；镜头保持连续，不切镜，不突然变焦，不改变主体身份或场景结构。",
    "若指引包含引号内台词，必须一字不改并保持自然口型同步；否则只保留与画面匹配的轻微环境声，不添加旁白、字幕或背景音乐。",
    "避免闪烁、噪点、像素块、面部或主体融化、身份漂移、肢体畸形、额外手指、服装漂移、背景跳变、镜头切换和不自然运动。",
    "Do not introduce gestures, poses, props, or actions that were not explicitly requested; do not add hand signs or a V gesture.",
  ].join("\n\n");
}
