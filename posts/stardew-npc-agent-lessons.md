---
title: 给星露谷 34 位 NPC 接中文对话与记忆时踩的坑
description: 记录 stardew-agent 单人开发版里的几个工程问题：让记忆跟着存档分叉、处理崩溃窗口与迟到回复，以及测试假通过的问题。
slug: stardew-npc-agent-lessons
url: https://hayasakaaiaiai.github.io/posts/stardew-npc-agent-lessons/
markdownUrl: https://hayasakaaiaiai.github.io/posts/stardew-npc-agent-lessons.md
pubDate: "2026-12-22"
author: mmj
category: engineering
tags:
  - Agent
  - TypeScript
  - SQLite
  - 状态一致性
  - 测试
lang: zh-CN
layout: article
readingTime: 3 分钟阅读
---

战队之外我自己在写一个叫 [stardew-agent](https://github.com/hayasakaaiaiai/stardew-agent) 的个人项目，想让星露谷物语里的 34 位社交 NPC 能用中文自由聊天、记住经历、按约定赴约。后端用 Node.js / TypeScript 写，通过本机 WebSocket 连接 SMAPI / C# Mod，游戏内直接复用原版对话框，目前是单人、开发版本。这篇不讲提示词，只讲存档一致性、崩溃恢复和测试。

## 玩家不保存就退出，记忆就得跟着存档走

普通聊天应用可以聊一句存一句，星露谷不行：玩家可以聊完一整天不保存直接退出，也可以随时读一个更早的旧档。如果当天边聊边正式入库，下次读旧档进来，NPC 就会记得「还没发生过的事」；按游戏日期去猜历史也靠不住，同一天反复读档重玩，前后几次的记忆就会串到一起。

所以我把记忆绑在存档点上。当天产生的内容先放工作区，等游戏真正保存成功后才提交；不保存就退出时直接丢弃工作区；读旧档时就从那个存档点分叉出去，绝不按日期猜历史。底层记忆存在 SQLite 里，做了中文检索。大致的状态流转如下（仅作示意）：

```ts
// 示意代码：工作区暂存与存档点分叉
function onChatCompleted(record: MemoryRecord) {
  workspace.stage(record); // 当天先放工作区
}

function onSaveSucceeded(checkpointId: string) {
  sqliteMemory.commitFrom(currentParentId, checkpointId, workspace.takeAll());
  currentParentId = checkpointId; // 游戏真正保存成功才提交
}

function onQuitWithoutSaving() {
  workspace.discard(); // 不保存退出就丢弃
}

function onOldSaveLoaded(savedCheckpointId: string) {
  workspace.discard();
  currentParentId = savedCheckpointId; // 读旧档时直接从该存档点分叉
}
```

## 崩溃窗口、迟到回复，和后端没开的时候

因为后端和游戏 Mod 分在两个进程里，中间总有一个崩溃窗口：模型回复其实已经生成了，但检查点还没落盘，这时候进程可能死掉。我的做法是动作开始前先记录意图，重启后按阶段重放，同时把模型回复和它的去重结果写进同一个事件里。遇到断线后补发的消息，统一按序号和内容摘要去重；如果玩家已经换天或者读档了，之前在路上迟到的回复一律不显示也不写入。

另外还有一个底线：后端没开也不能影响正常玩游戏。后端未就绪时，Mod 直接保持原版对话，任何时候都不阻止原版存档。

## 106/108 的绿灯，和漏写断言的假通过

2026 年 10 月 24 日做真实游戏测试时，自动检查过了 106/108，乍一看挺稳。可仔细去对七个真实模型场景，从头到尾完整符合预期的其实只有 4 个，模型还是会漏记约定、自己编造细节。至于跑出 41/41 全过的固定反例，也只能说明写死的固定规则没坏，管不住模型自由生成时的偏差。

测试自己也会骗人。最初有两段「主动邀约」的测试显示通过，但里面根本没断言邀约标记。那种结果不能算数，补上断言后又重跑了一遍。为了不把正常存档搞坏，测试全程用独立存档副本跑，跑前跑后都会核对原存档的哈希。

## 把「做了」和「确认做成了」分开记

写这个项目和在战队调机器人仿真，最后撞上的是同一个教训。机器人放下方块不代表放稳了，得靠相机确认；这边调用跑完了、甚至测试脚本跑绿了，也不等于约定真记住了或者标记真立上了。老老实实把「做了」和「确认做成了」分开记，是我现在写状态和测试时都会先想的事。
