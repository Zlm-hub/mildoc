<script setup>
import { ref, watch } from 'vue'
import SourceCard from './SourceCard.vue'
import { fetchImage } from '../api/chat.js'

const props = defineProps({
  message: { type: Object, required: true }
})

// 答案正文内联图片：把 answer 里的 [图N] 占位符替换成内联 <img>
// 图片位置由 LLM 在生成答案时按内容坐标（讲到哪里就引用哪张图）推算，前端只负责替换渲染。
const segments = ref([])
watch(
  () => props.message.text,
  async (text) => {
    if (!text) {
      segments.value = []
      return
    }
    const map = props.message.image_map || {}
    const hasMap = Object.keys(map).length > 0
    const parts = []
    const re = /\[图\s*(\d+)\]/g
    let last = 0
    let m
    while ((m = re.exec(text)) !== null) {
      if (m.index > last) parts.push({ type: 'text', value: text.slice(last, m.index) })
      const img = map[m[1]]
      if (img) {
        const b64 = await fetchImage(img.image_path)
        parts.push({
          type: 'image',
          src: b64 ? `data:image/png;base64,${b64}` : null,
          alt: img.image_path
        })
      } else if (hasMap) {
        // 有 image_map 但该编号不存在（理论不发生），保留原文防吞字
        parts.push({ type: 'text', value: m[0] })
      }
      // 无 image_map（历史消息）：丢弃占位符，显示干净文本
      last = m.index + m[0].length
    }
    if (last < text.length) parts.push({ type: 'text', value: text.slice(last) })
    segments.value = parts
  },
  { immediate: true }
)
</script>

<template>
  <div
    class="md-row"
    :class="{
      'is-user': message.role === 'user',
      'is-bot': message.role === 'bot',
      'is-system': message.role === 'system'
    }"
  >
    <div v-if="message.role === 'system'" class="md-system">{{ message.text }}</div>

    <template v-else>
      <div v-if="message.role === 'bot'" class="md-avatar" aria-hidden="true">
        <svg viewBox="0 0 24 24" width="20" height="20">
          <path
            fill="currentColor"
            d="M12 2a2 2 0 0 1 2 2v1h3a3 3 0 0 1 3 3v8a3 3 0 0 1-3 3H7a3 3 0 0 1-3-3V8a3 3 0 0 1 3-3h3V4a2 2 0 0 1 2-2Zm-3 7a1.5 1.5 0 1 0 0 3 1.5 1.5 0 0 0 0-3Zm6 0a1.5 1.5 0 1 0 0 3 1.5 1.5 0 0 0 0-3Z"
          />
        </svg>
      </div>

      <div class="md-bubble" :class="{ 'is-error': message.error }">
        <div v-if="message.typing" class="md-typing">
          <span></span><span></span><span></span>
        </div>
        <template v-else>
          <div class="md-text">
            <template v-for="(seg, i) in segments" :key="i">
              <span v-if="seg.type === 'text'">{{ seg.value }}</span>
              <img
                v-else-if="seg.type === 'image' && seg.src"
                :src="seg.src"
                :alt="seg.alt"
                class="md-inline-img"
              />
            </template>
          </div>
          <div
            v-if="message.role === 'bot' && message.sources && message.sources.length"
            class="md-sources"
          >
            <div class="md-sources-title">参考来源（{{ message.sources.length }}）</div>
            <SourceCard
              v-for="(s, i) in message.sources"
              :key="i"
              :source="s"
            />
          </div>
        </template>
      </div>
    </template>
  </div>
</template>

<style scoped>
.md-row {
  display: flex;
  gap: 12px;
  align-items: flex-end;
  max-width: 100%;
}
.md-row.is-user {
  flex-direction: row-reverse;
}
.md-avatar {
  width: 38px;
  height: 38px;
  flex: 0 0 38px;
  border-radius: 50%;
  background: var(--md-primary-soft);
  color: var(--md-primary);
  display: flex;
  align-items: center;
  justify-content: center;
}
.md-bubble {
  max-width: 75%;
  padding: 14px 18px;
  border-radius: 18px;
  font-size: 15.5px;
  line-height: 1.65;
  background: var(--md-bot-bubble);
  border: 1px solid var(--md-border);
  box-shadow: 0 2px 8px rgba(31, 39, 51, 0.04);
  word-break: break-word;
  white-space: pre-wrap;
}
.md-row.is-user .md-bubble {
  background: var(--md-user-bubble);
  color: #fff;
  border: none;
  border-bottom-right-radius: 5px;
}
.md-row.is-bot .md-bubble {
  border-bottom-left-radius: 5px;
}
.md-bubble.is-error {
  background: #fff3f3;
  border-color: #ffd5d5;
  color: #d23b3b;
}
.md-text {
  margin: 0;
  white-space: pre-wrap;
}
.md-inline-img {
  display: block;
  max-width: 480px;
  width: auto;
  height: auto;
  margin: 12px 0;
  border-radius: 8px;
  border: 1px solid var(--md-border);
  box-shadow: 0 2px 8px rgba(31, 39, 51, 0.06);
  background: #fff;
}
.md-system {
  align-self: center;
  font-size: 12.5px;
  color: #b06a00;
  background: #fff6e6;
  border: 1px solid #ffe2b0;
  padding: 6px 12px;
  border-radius: 999px;
}
.md-sources {
  margin-top: 12px;
  border-top: 1px dashed var(--md-border);
  padding-top: 10px;
}
.md-sources-title {
  font-size: 13px;
  color: var(--md-text-soft);
  margin-bottom: 8px;
}

/* 打字指示器 */
.md-typing {
  display: flex;
  gap: 4px;
  padding: 4px 2px;
}
.md-typing span {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--md-text-faint);
  animation: md-bounce 1.2s infinite ease-in-out;
}
.md-typing span:nth-child(2) {
  animation-delay: 0.18s;
}
.md-typing span:nth-child(3) {
  animation-delay: 0.36s;
}
@keyframes md-bounce {
  0%,
  80%,
  100% {
    transform: translateY(0);
    opacity: 0.5;
  }
  40% {
    transform: translateY(-5px);
    opacity: 1;
  }
}
</style>
