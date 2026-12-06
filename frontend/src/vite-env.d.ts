/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** 'static' 时前端读取预计算快照，不依赖后端 */
  readonly VITE_DEMO_MODE?: 'static' | 'local'
  /** 本地后端地址，默认同源代理到 127.0.0.1:8001 */
  readonly VITE_API_BASE?: string
}

interface ImportMeta {
  readonly env: ImportMetaEnv
}
