# Phase 1: api-enhanced 接口映射

本文档记录 `app/music/api_enhanced_provider.py` 与
`https://github.com/neteaseCloudMusicApiEnhanced/api-enhanced` 仓库之间的映射依据。

## 1. 查阅日期

2026-07-10 (本机开发环境调研)。

## 2. 查阅的来源

- 仓库根 README:
  https://github.com/neteaseCloudMusicApiEnhanced/api-enhanced
- 源码模块文件:
  - `module/cloudsearch.js`
  - `module/song_url_v1.js`
  - `module/song_url.js`
  - `module/song_detail.js`
  - `module/check_music.js`
  - `module/toplist.js`
  - `module/playlist_hot.js`
  - `module/top_playlist.js`
  - `module/playlist_track_all.js`
  - `server.js` (路由注册逻辑)
- 运行时探活: `http://127.0.0.1:3000` 上一个本地 api-enhanced 实例
  （开发者机器上已经运行，因此可以做实际的 HTTP 探测）。

## 3. 路由约定（来自 `server.js`）

`server.js` 通过 `fs.readdir(module)` 自动加载 `module/*.js`，每个模块按以下规则
注册到 Express：

```js
const parseRoute = (fileName) =>
  `/${fileName.replace(/\.js$/i, '').replace(/_/g, '/')}`
```

因此：

| 模块文件                   | 暴露的 HTTP 路由           |
|---------------------------|----------------------------|
| `module/cloudsearch.js`   | `POST /cloudsearch`        |
| `module/song_url.js`      | `POST /song/url`           |
| `module/song_url_v1.js`   | `POST /song/url/v1`        |
| `module/song_detail.js`   | `POST /song/detail`        |
| `module/check_music.js`   | `POST /check/music`        |
| `module/toplist.js`       | `POST /toplist`            |
| `module/playlist_hot.js`  | `POST /playlist/hot`       |
| `module/top_playlist.js`  | `POST /top/playlist`       |
| `module/playlist_track_all.js` | `POST /playlist/track/all` |

Express 使用 `app.all(moduleDef.route, ...)`，所以客户端必须命中完整路径才能匹配，
例如 `/song/url/v1` 不能写成 `/song/url/v1/`。

## 4. 搜索接口

### 路径与方法

```
POST /cloudsearch
```

### 请求参数（application/json 或 form）

`module/cloudsearch.js` 直接转发为内部参数：

| 字段       | 类型   | 必填 | 含义                                                  |
|------------|--------|------|-------------------------------------------------------|
| `keywords` | string | 是   | 搜索关键词                                            |
| `type`     | int    | 否   | 1=单曲, 10=专辑, 100=歌手, 1000=歌单, …（默认 1）     |
| `limit`    | int    | 否   | 单页条数，默认 30                                     |
| `offset`   | int    | 否   | 偏移，默认 0                                          |

我们在 `ApiEnhancedMusicProvider.search()` 中固定传 `type=1`、`limit=limit`。

### 响应结构（实测）

```json
{
  "code": 200,
  "result": {
    "songs": [
      {
        "id": 210049,
        "name": "布拉格广场",
        "ar": [{"id": 7219, "name": "蔡依林"}, {"id": 6452, "name": "周杰伦"}],
        "al": {"id": 21349, "name": "看我72变", "picUrl": "..."},
        "dt": 294600,
        "fee": 1,
        "mark": 17179877376
      }
    ],
    "songCount": 269
  }
}
```

### 字段映射

| TrackDTO 字段 | 上游字段路径                                  |
|---------------|-----------------------------------------------|
| `id`          | `result.songs[i].id`                          |
| `name`        | `result.songs[i].name`                        |
| `artists`     | `result.songs[i].ar[].name`（去空）           |
| `album`       | `result.songs[i].al.name`                     |
| `duration_ms` | `result.songs[i].dt`                          |
| `playable_url`| `None`（搜索接口不带 URL，播放时再查）        |
| `source`      | 常量 `"api_enhanced"`                         |
| `extra`       | `mark` / `fee` 等其他调试字段                 |

字段缺失时使用默认值（`""`, `0`, `None`），不会抛出 KeyError。

## 5. 获取播放 URL

### 路径与方法

```
POST /song/url/v1
```

### 请求参数

| 字段    | 类型   | 必填 | 含义                                                 |
|---------|--------|------|------------------------------------------------------|
| `id`    | string | 是   | 单个歌曲 ID（string 或 int，模块内部转成 `[id]`）    |
| `level` | string | 是   | `standard` / `exhigh` / `lossless` / `hires` / `sky` |

### 响应结构（实测）

```json
{
  "code": 200,
  "data": [
    {
      "id": 210049,
      "url": "http://m802.music.126.net/.../...mp3",
      "br": 128012,
      "size": 481115,
      "type": "mp3",
      "level": "standard",
      "code": 200,
      "fee": 1
    }
  ]
}
```

### 字段映射

`get_playable_url(track_id)` 调用 `/song/url/v1`，使用 `level=standard`，并携带
`x-apicache-bypass: 1`。这是必要的：该本地服务的通用缓存键不包含 POST JSON body，连续
不同 `id` 的 URL 请求否则可能命中同一缓存响应。

客户端只返回 `data` 中 `id` 与请求的 `track_id` 精确一致的条目的 `url`。若响应没有该 ID、
该条目的 `code != 200` 或 URL 为空，则返回 `None`，由 `MusicService` 转成「该歌曲当前不可播放」
回复。双重保护确保异常或缓存错配不会导致界面显示一首歌、播放器却收到另一首歌的 URL。

## 6. 泛推荐榜单与分类歌单

2026-07-14 在本机 `http://127.0.0.1:3000` 实测以下路由均返回 `code: 200`：

| 用途 | 路径 | 请求体 | 关键响应字段 |
|------|------|--------|--------------|
| 官方榜单元数据 | `POST /toplist` | `{}` | `list[].id`、`list[].name`、`list[].trackCount` |
| 热门标签 | `POST /playlist/hot` | `{}` | `tags[].name`，包含华语、流行、民谣、摇滚等 |
| 标签热门歌单 | `POST /top/playlist` | `{"cat":"华语","order":"hot","limit":5,"offset":0}` | `playlists[].id`、`playlists[].name` |
| 歌单歌曲 | `POST /playlist/track/all` | `{"id":"歌单ID","limit":20,"offset":0}` | `songs[].id`、`songs[].name`、`songs[].ar`、`songs[].al`、`songs[].dt` |

`/toplist` 中的“热歌榜”当前 ID 为 `3778678`，但客户端不硬编码该值：每 15 分钟重新按榜单名称解析 ID。
`/playlist/track/all` 的歌曲字段与 `/cloudsearch` 的单曲字段一致，可使用相同的 `TrackDTO` 映射。

这些路由也会受 POST body 缓存缺陷影响。例如先请求 A 歌单再请求 B 歌单时，B 可能错误返回 A 的曲目。因此
`/toplist`、`/top/playlist` 和 `/playlist/track/all` 同样必须带
`x-apicache-bypass: 1`；不能只对播放 URL 请求使用该头。

应用策略：没有明确风格的泛推荐先取官方热歌榜；明确或持久化的标签偏好取对应的热门歌单。候选只是一层元数据来源，
`MusicService` 仍要逐首调用 `/song/url/v1`，过滤不可播放、重复、近期已推荐/播放或被排除歌手的歌曲后，才允许进入确认播放槽位。

## 7. 无登录状态下的限制

- `cloudsearch` 和 `song/url/v1` 在不需要登录的情况下均可工作（已实测）。
- 部分歌曲 `fee=1`（VIP）或 `mark` 标记无版权时，URL 可能为 `null` 或不可播放。
- 我们不实现登录、Cookie 管理、扫码、VIP 解锁。Provider 也不向远端发送任何
  Cookie / Authorization 头。
- 上游返回 `code != 200` 时，Provider 不抛 KeyError，而是把它视为「不可用」，
  转换为本项目自定义 `MusicProviderError`。

## 8. 错误码 / 异常响应

- HTTP 非 2xx：由 `httpx.HTTPStatusError` 抛出，Provider 包装成 `MusicProviderError`。
- HTTP 200 但 JSON `code != 200`：`search` 返回空列表，`get_playable_url` 返回 None。
- 网络超时（`MUSIC_API_TIMEOUT_SECONDS`，默认 10s）或连接拒绝：包装成
  `MusicProviderError("MusicProviderUnavailable: …")`，由 `MusicService` 捕获并
  返回「音乐服务暂时不可用」。

## 9. 无法确认的事项

- 上游是否在某些网络环境下需要 `ENABLE_GENERAL_UNBLOCK=true` 才能拿到可播放 URL。
  我们不在代码中开启；如要开启，由用户在部署端配置上游服务。
- 登录后的私人 FM、每日推荐或用户个人歌单：仍未映射。
- 登录后接口（如私人 FM、每日推荐、VIP 解锁）：阶段一明确不做。

## 10. 日志与隐私

- 任何远端交互日志均不打印 Cookie、Authorization、API key。
- Provider 不存储任何 Cookie 或 token。
