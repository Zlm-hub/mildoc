<script setup>
import { ref, onMounted, watch } from 'vue'
import { fetchImage } from '../api/chat'

const props = defineProps({
  source: { type: Object, required: true }
})

const imageUrls = ref([])

function fmtScore(s) {
  if (s === null || s === undefined) return null
  return Number(s).toFixed(3)
}

async function loadImages() {
  const imgs = props.source.images || []
  if (!imgs.length) {
    imageUrls.value = []
    return
  }
  const urls = await Promise.all(
    imgs.map(async (im) => {
      try {
        const b64 = await fetchImage(im.image_path)
        return b64 ? `data:image/png;base64,${b64}` : null
      } catch (e) {
        return null
      }
    })
  )
  imageUrls.value = urls.filter(Boolean)
}

onMounted(loadImages)
watch(() => props.source, loadImages)
</script>

<template>
  <details class="md-source">
    <summary>
      <span class="md-dot"></span>
      <span class="md-src-name">{{ source.doc_name || '未知文档' }}</span>
      <span
        v-if="source.doc_type && source.doc_type !== 'unknown'"
        class="md-tag"
        >{{ source.doc_type }}</span
      >
      <span v-if="fmtScore(source.similarity_score)" class="md-score"
        >相关度 {{ fmtScore(source.similarity_score) }}</span
      >
    </summary>
    <div class="md-src-body">
      <div v-if="source.doc_path_name" class="md-src-path">
        {{ source.doc_path_name }}
      </div>
      <div v-if="imageUrls.length" class="md-src-images">
        <img
          v-for="(u, i) in imageUrls"
          :key="i"
          :src="u"
          class="md-src-img"
          loading="lazy"
          alt="来源配图"
        />
      </div>
      <div class="md-src-preview">{{ source.content_preview || '（无预览）' }}</div>
    </div>
  </details>
</template>

<style scoped>
.md-source {
  background: #f8fafc;
  border: 1px solid var(--md-border);
  border-radius: 10px;
  padding: 6px 10px;
  margin-bottom: 6px;
  font-size: 12.5px;
}
.md-source summary {
  cursor: pointer;
  display: flex;
  align-items: center;
  gap: 6px;
  list-style: none;
  color: var(--md-text);
}
.md-source summary::-webkit-details-marker {
  display: none;
}
.md-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: var(--md-primary);
  flex: 0 0 6px;
}
.md-src-name {
  font-weight: 600;
}
.md-tag {
  font-size: 11px;
  color: var(--md-primary);
  background: var(--md-primary-soft);
  padding: 1px 7px;
  border-radius: 999px;
}
.md-score {
  margin-left: auto;
  color: var(--md-text-faint);
  font-size: 11px;
}
.md-src-body {
  margin-top: 6px;
  padding-top: 6px;
  border-top: 1px dashed var(--md-border);
}
.md-src-path {
  color: var(--md-text-faint);
  font-size: 11px;
  margin-bottom: 4px;
  word-break: break-all;
}
.md-src-images {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(140px, 1fr));
  gap: 8px;
  margin-bottom: 6px;
}
.md-src-img {
  width: 100%;
  height: auto;
  max-height: 220px;
  object-fit: contain;
  background: #f1f5f9;
  border: 1px solid var(--md-border);
  border-radius: 6px;
}
.md-src-preview {
  color: var(--md-text-soft);
  line-height: 1.55;
  white-space: pre-wrap;
}
</style>
