import 'dotenv/config';
import express from 'express';
import http from 'http';
import path from 'path';
import { fileURLToPath } from 'url';
import { WebSocketServer } from 'ws';
import { createServer as createViteServer } from 'vite';
import { type AuthRequest, optionalAuth, requireAuth } from './src/middleware/auth.ts';
import { getOrCreateUser, updateUserPreferences } from './src/db/users.ts';
import {
  ensureSeededAndIngested,
  getCorpusStats,
  searchDictionaryEntries,
} from './src/services/lscIngestion.ts';
import {
  explainSignOrPhraseWithAi,
  formatGeminiError,
  recognizeSignFrames,
  synthesizeSpokenAudio,
  transcribeSpeechAudio,
  translateSpokenText,
  translateSpokenToSignPlan,
} from './src/services/geminiEngine.ts';
import { centralLinguisticService } from './src/services/linguisticService.ts';
import { ensureLscLexiconLoaded } from './src/services/lscKnowledgeBase.ts';
import {
  deleteAllUserHistory,
  deleteUserConversation,
  listLinguisticContributions,
  listUserConversations,
  recordConversationExchange,
  reviewLinguisticContribution,
  submitLinguisticContribution,
} from './src/services/platformRepository.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

async function startServer() {
  const app = express();
  const server = http.createServer(app);
  const PORT = Number(process.env.PORT) || 3000;

  app.use(express.json({ limit: '18mb' }));

  // Real-time Bidirectional Linguistic WebSocket Bus (/ws/conversations)
  const wss = new WebSocketServer({ noServer: true });

  server.on('upgrade', (request, socket, head) => {
    const reqUrl = new URL(request.url || '/', 'http://localhost');
    if (reqUrl.pathname.startsWith('/ws/conversations')) {
      const roomParam = reqUrl.searchParams.get('room');
      wss.handleUpgrade(request, socket, head, (ws) => {
        centralLinguisticService.attachWebSocketClient(ws, roomParam);
      });
    }
  });

  // --- Auth & User Profile ---
  app.post('/api/v1/auth/sync', requireAuth, async (req: AuthRequest, res) => {
    try {
      const uid = req.user!.uid;
      const email = req.user!.email || `${uid}@globalsign.local`;
      const name = req.user!.name || null;
      const profile = await getOrCreateUser(uid, email, name);
      res.json({ user: profile });
    } catch (error: unknown) {
      const msg = error instanceof Error ? error.message : 'Error al sincronizar usuario.';
      res.status(500).json({ error: msg });
    }
  });

  app.patch('/api/v1/users/preferences', requireAuth, async (req: AuthRequest, res) => {
    try {
      const updated = await updateUserPreferences(req.user!.uid, {
        preferredSignLanguage: req.body?.preferredSignLanguage,
        preferredSpokenLanguage: req.body?.preferredSpokenLanguage,
        historyConsent:
          typeof req.body?.historyConsent === 'boolean' ? req.body.historyConsent : undefined,
        trainingConsent:
          typeof req.body?.trainingConsent === 'boolean' ? req.body.trainingConsent : undefined,
        organization: req.body?.organization,
      });
      res.json({ user: updated });
    } catch (error: unknown) {
      const msg = error instanceof Error ? error.message : 'Error al actualizar preferencias.';
      res.status(500).json({ error: msg });
    }
  });

  // --- Language Center & Lexicographic Corpus ---
  app.get('/api/v1/corpus/overview', async (_req, res) => {
    try {
      const stats = await getCorpusStats();
      res.json(stats);
    } catch (error: unknown) {
      const msg = error instanceof Error ? error.message : 'Error al cargar el catálogo lingüístico.';
      res.status(500).json({ error: msg });
    }
  });

  app.get('/api/v1/dictionary/entries', async (req, res) => {
    try {
      const result = await searchDictionaryEntries({
        query: typeof req.query.q === 'string' ? req.query.q : undefined,
        handshape: typeof req.query.handshape === 'string' ? req.query.handshape : undefined,
        bimanual: typeof req.query.bimanual === 'string' ? req.query.bimanual : undefined,
        status: typeof req.query.status === 'string' ? req.query.status : undefined,
        disambiguatedOnly: req.query.disambiguated === 'true',
        limit: Number(req.query.limit) || 48,
        offset: Number(req.query.offset) || 0,
      });
      res.json(result);
    } catch (error: unknown) {
      const msg = error instanceof Error ? error.message : 'Error al buscar en el diccionario LSC.';
      res.status(500).json({ error: msg });
    }
  });

  app.post('/api/v1/admin/ingest-lsc', requireAuth, async (_req: AuthRequest, res) => {
    try {
      const report = await ensureSeededAndIngested(true);
      res.json({ status: 'completed', report });
    } catch (error: unknown) {
      const msg = error instanceof Error ? error.message : 'Error al ejecutar la re-ingesta LSC.';
      res.status(500).json({ error: msg });
    }
  });

  // --- Global Sign Semantic Engine (GSSE) & Sign Generation (GSG) ---
  app.post('/api/v1/translation/sign', optionalAuth, async (req: AuthRequest, res) => {
    try {
      const sourceText = String(req.body?.text || '').trim();
      const sourceLanguage = String(req.body?.source_language || 'es-CO');
      const targetSignLanguage = String(req.body?.target_language || 'LSC');
      const saveHistory = Boolean(req.body?.save_history);
      const conversationId = req.body?.session_id ? String(req.body.session_id) : null;

      if (!sourceText) {
        return res.status(400).json({ error: 'Ingrese un mensaje de texto o voz para traducir.' });
      }
      if (sourceText.length > 1200) {
        return res.status(400).json({ error: 'El texto excede el límite de 1.200 caracteres por turno.' });
      }

      const result = await translateSpokenToSignPlan({
        sourceText,
        sourceLanguage,
        targetSignLanguage,
        discourseContext: req.body?.context ? String(req.body.context) : undefined,
      });

      let savedRecord: { conversationId: string; messageId: string; translationId: string } | null =
        null;
      if (saveHistory && req.user?.uid) {
        await getOrCreateUser(
          req.user.uid,
          req.user.email || `${req.user.uid}@globalsign.local`,
          req.user.name || null
        );
        savedRecord = await recordConversationExchange({
          uid: req.user.uid,
          conversationId,
          sourceLanguageCode: sourceLanguage,
          targetLanguageCode: targetSignLanguage,
          direction: 'spoken_to_sign',
          modality: req.body?.input_type === 'speech' ? 'speech' : 'text',
          sourceText,
          translatedText: result.naturalTranslationGlossLine,
          semanticData: result.semantic,
          glossSequence: result.glossSequence,
          confidence: result.confidence,
          modelVersion: result.modelVersion,
          warnings: result.warnings,
        });
      }

      res.json({
        status: result.semantic.clarification_prompt ? 'clarification_suggested' : 'ok',
        source_language: sourceLanguage,
        target_language: targetSignLanguage,
        semantic: result.semantic,
        gloss_sequence: result.glossSequence,
        gloss_line: result.naturalTranslationGlossLine,
        confidence: result.confidence,
        warnings: result.warnings,
        model_version: result.modelVersion,
        retention_applied: savedRecord ? 'consent_saved' : 'ephemeral_memory_only',
        session_id: savedRecord?.conversationId || conversationId,
      });
    } catch (error: unknown) {
      res.status(503).json({ error: formatGeminiError(error) });
    }
  });

  // --- Global Sign Recognition (GSR - Camera Frames -> Spoken Text) ---
  app.post('/api/v1/recognition/sign', optionalAuth, async (req: AuthRequest, res) => {
    try {
      const frames = Array.isArray(req.body?.frames) ? req.body.frames : [];
      const sourceSignLanguage = String(req.body?.source_language || 'LSC');
      const targetSpokenLanguage = String(req.body?.target_language || 'es-CO');
      const saveHistory = Boolean(req.body?.save_history);
      const conversationId = req.body?.session_id ? String(req.body.session_id) : null;

      if (frames.length === 0) {
        return res
          .status(400)
          .json({ error: 'No se recibieron fotogramas válidos desde la cámara.' });
      }

      const recognition = await recognizeSignFrames({
        framesBase64: frames,
        sourceSignLanguage,
        targetSpokenLanguage,
      });

      let savedRecord: { conversationId: string; messageId: string; translationId: string } | null =
        null;
      if (saveHistory && req.user?.uid && recognition.spokenTranslation) {
        await getOrCreateUser(
          req.user.uid,
          req.user.email || `${req.user.uid}@globalsign.local`,
          req.user.name || null
        );
        savedRecord = await recordConversationExchange({
          uid: req.user.uid,
          conversationId,
          sourceLanguageCode: sourceSignLanguage,
          targetLanguageCode: targetSpokenLanguage,
          direction: 'sign_to_spoken',
          modality: 'video_sign',
          sourceText: recognition.recognizedGlosses.join(' ') || '[Segmento visual]',
          translatedText: recognition.spokenTranslation,
          semanticData: recognition.visualObservations,
          glossSequence: recognition.avatarGlossSequence,
          confidence: recognition.confidence,
          modelVersion: recognition.modelVersion,
          warnings: recognition.warnings,
        });
      }

      res.json({
        status: recognition.needsClarification ? 'clarification_required' : 'experimental_ok',
        recognized_glosses: recognition.recognizedGlosses,
        spoken_translation: recognition.spokenTranslation,
        alternatives: recognition.alternatives,
        avatar_gloss_sequence: recognition.avatarGlossSequence,
        visual_observations: recognition.visualObservations,
        confidence: recognition.confidence,
        needs_clarification: recognition.needsClarification,
        clarification_message: recognition.clarificationMessage,
        warnings: recognition.warnings,
        model_version: recognition.modelVersion,
        retention_applied: savedRecord ? 'consent_saved' : 'ephemeral_memory_only',
        session_id: savedRecord?.conversationId || conversationId,
      });
    } catch (error: unknown) {
      res.status(503).json({ error: formatGeminiError(error) });
    }
  });

  // --- Central Linguistic Processing Service Endpoints (/api/v1/linguistic/* & /api/v1/orchestrate) ---
  app.get('/api/v1/linguistic/session/:roomCode', (req, res) => {
    try {
      const snapshot = centralLinguisticService.getRoomSnapshot(req.params.roomCode);
      res.json({ snapshot });
    } catch (error: unknown) {
      const msg = error instanceof Error ? error.message : 'Error al obtener estado de la sala.';
      res.status(500).json({ error: msg });
    }
  });

  app.post('/api/v1/linguistic/process', optionalAuth, async (req: AuthRequest, res) => {
    try {
      const direction =
        req.body?.direction === 'sign_to_spoken' ? 'sign_to_spoken' : 'spoken_to_sign';
      const roomCode = req.body?.room_code ? String(req.body.room_code) : 'SALA-LSC';

      if (direction === 'spoken_to_sign') {
        const turn = await centralLinguisticService.processSpokenToSignTurn({
          roomCode,
          sessionId: req.body?.session_id ? String(req.body.session_id) : null,
          text: req.body?.text ? String(req.body.text) : undefined,
          audioBase64: req.body?.audio_base64 ? String(req.body.audio_base64) : undefined,
          mimeType: req.body?.mime_type ? String(req.body.mime_type) : undefined,
          spokenLanguage: String(req.body?.spoken_language || 'es-CO'),
          signLanguage: String(req.body?.sign_language || 'LSC'),
          secondarySpokenLanguage: req.body?.secondary_spoken_language
            ? String(req.body.secondary_spoken_language)
            : undefined,
          includeSecondaryTranslation: Boolean(req.body?.include_secondary_translation),
          autoVoice: Boolean(req.body?.auto_voice),
          saveHistory: Boolean(req.body?.save_history),
          discourseContext: req.body?.context ? String(req.body.context) : undefined,
          user: req.user || null,
        });
        return res.json({
          turn,
          snapshot: centralLinguisticService.getRoomSnapshot(turn.roomCode),
        });
      }

      const turn = await centralLinguisticService.processSignToSpokenTurn({
        roomCode,
        sessionId: req.body?.session_id ? String(req.body.session_id) : null,
        frames: Array.isArray(req.body?.frames) ? req.body.frames : undefined,
        glosses: Array.isArray(req.body?.glosses)
          ? req.body.glosses.map((g: unknown) => String(g))
          : undefined,
        signLanguage: String(req.body?.sign_language || 'LSC'),
        spokenLanguage: String(req.body?.spoken_language || 'es-CO'),
        autoVoice: Boolean(req.body?.auto_voice),
        saveHistory: Boolean(req.body?.save_history),
        discourseContext: req.body?.context ? String(req.body.context) : undefined,
        user: req.user || null,
      });

      return res.json({
        turn,
        snapshot: centralLinguisticService.getRoomSnapshot(roomCode),
      });
    } catch (error: unknown) {
      const formatted = formatGeminiError(error);
      const status =
        formatted.includes('No se detectó') || formatted.includes('Envíe fotogramas') ? 400 : 503;
      res.status(status).json({ error: formatted });
    }
  });

  app.post('/api/v1/linguistic/stream', optionalAuth, async (req: AuthRequest, res) => {
    res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Connection', 'keep-alive');
    res.flushHeaders?.();

    const sendSse = (eventType: string, payload: Record<string, unknown>) => {
      res.write(`data: ${JSON.stringify({ event_type: eventType, ...payload })}\n\n`);
    };

    try {
      const direction =
        req.body?.direction === 'sign_to_spoken' ? 'sign_to_spoken' : 'spoken_to_sign';
      const roomCode = req.body?.room_code ? String(req.body.room_code) : 'SALA-LSC';

      if (direction === 'spoken_to_sign') {
        await centralLinguisticService.processSpokenToSignTurn(
          {
            roomCode,
            sessionId: req.body?.session_id ? String(req.body.session_id) : null,
            text: req.body?.text ? String(req.body.text) : undefined,
            audioBase64: req.body?.audio_base64 ? String(req.body.audio_base64) : undefined,
            mimeType: req.body?.mime_type ? String(req.body.mime_type) : undefined,
            spokenLanguage: String(req.body?.spoken_language || 'es-CO'),
            signLanguage: String(req.body?.sign_language || 'LSC'),
            secondarySpokenLanguage: req.body?.secondary_spoken_language
              ? String(req.body.secondary_spoken_language)
              : undefined,
            includeSecondaryTranslation: Boolean(req.body?.include_secondary_translation),
            autoVoice: Boolean(req.body?.auto_voice),
            saveHistory: Boolean(req.body?.save_history),
            discourseContext: req.body?.context ? String(req.body.context) : undefined,
            user: req.user || null,
          },
          sendSse
        );
      } else {
        await centralLinguisticService.processSignToSpokenTurn(
          {
            roomCode,
            sessionId: req.body?.session_id ? String(req.body.session_id) : null,
            frames: Array.isArray(req.body?.frames) ? req.body.frames : undefined,
            glosses: Array.isArray(req.body?.glosses)
              ? req.body.glosses.map((g: unknown) => String(g))
              : undefined,
            signLanguage: String(req.body?.sign_language || 'LSC'),
            spokenLanguage: String(req.body?.spoken_language || 'es-CO'),
            autoVoice: Boolean(req.body?.auto_voice),
            saveHistory: Boolean(req.body?.save_history),
            discourseContext: req.body?.context ? String(req.body.context) : undefined,
            user: req.user || null,
          },
          sendSse
        );
      }
      res.write('data: [DONE]\n\n');
      res.end();
    } catch (error: unknown) {
      sendSse('linguistic:error', { message: formatGeminiError(error) });
      res.end();
    }
  });

  app.post('/api/v1/orchestrate', optionalAuth, async (req: AuthRequest, res) => {
    try {
      const direction =
        req.body?.direction === 'sign_to_spoken' ? 'sign_to_spoken' : 'spoken_to_sign';
      const spokenLanguage = String(req.body?.spoken_language || 'es-CO');
      const signLanguage = String(req.body?.sign_language || 'LSC');
      const roomCode = req.body?.room_code ? String(req.body.room_code) : 'SALA-LSC';

      if (direction === 'spoken_to_sign') {
        const turn = await centralLinguisticService.processSpokenToSignTurn({
          roomCode,
          sessionId: req.body?.session_id ? String(req.body.session_id) : null,
          text: req.body?.text ? String(req.body.text) : undefined,
          audioBase64: req.body?.audio_base64 ? String(req.body.audio_base64) : undefined,
          mimeType: req.body?.mime_type ? String(req.body.mime_type) : undefined,
          spokenLanguage,
          signLanguage,
          secondarySpokenLanguage: req.body?.secondary_spoken_language
            ? String(req.body.secondary_spoken_language)
            : undefined,
          includeSecondaryTranslation: Boolean(req.body?.include_secondary_translation),
          autoVoice: Boolean(req.body?.auto_voice),
          saveHistory: Boolean(req.body?.save_history),
          discourseContext: req.body?.context ? String(req.body.context) : undefined,
          user: req.user || null,
        });

        return res.json({
          direction: 'spoken_to_sign',
          transcribed_text: turn.spokenText,
          cross_translated_text: turn.crossTranslatedText,
          semantic: turn.semantic,
          gloss_sequence: turn.glossSequence,
          gloss_line: turn.glossLine,
          confidence: turn.confidence,
          warnings: turn.warnings,
          model_version: turn.modelVersion,
          wav_base64: turn.wavBase64,
          retention_applied: turn.retentionApplied,
          session_id: turn.sessionId,
          room_code: turn.roomCode,
          turn,
        });
      }

      const turn = await centralLinguisticService.processSignToSpokenTurn({
        roomCode,
        sessionId: req.body?.session_id ? String(req.body.session_id) : null,
        frames: Array.isArray(req.body?.frames) ? req.body.frames : undefined,
        glosses: Array.isArray(req.body?.glosses)
          ? req.body.glosses.map((g: unknown) => String(g))
          : undefined,
        signLanguage,
        spokenLanguage,
        autoVoice: Boolean(req.body?.auto_voice),
        saveHistory: Boolean(req.body?.save_history),
        discourseContext: req.body?.context ? String(req.body.context) : undefined,
        user: req.user || null,
      });

      if (!turn) {
        return res.status(400).json({
          error: 'No se detectaron señas reconocibles en el segmento enviado.',
        });
      }

      return res.json({
        direction: 'sign_to_spoken',
        recognized_glosses: turn.glossLine ? turn.glossLine.split(' ') : [],
        spoken_translation: turn.spokenText,
        alternatives: turn.alternatives || [],
        avatar_gloss_sequence: turn.glossSequence,
        visual_observations: turn.visualObservations || {
          handshape: '5',
          location: 'neutral_space',
          bimanual: false,
          nonManualMarkers: [],
        },
        confidence: turn.confidence,
        needs_clarification: Boolean(turn.needsClarification),
        clarification_message: turn.clarificationMessage || null,
        warnings: turn.warnings,
        model_version: turn.modelVersion,
        wav_base64: turn.wavBase64,
        retention_applied: turn.retentionApplied,
        session_id: turn.sessionId,
        room_code: turn.roomCode,
        turn,
      });
    } catch (error: unknown) {
      const formatted = formatGeminiError(error);
      const status =
        formatted.includes('No se detectó') || formatted.includes('Envíe fotogramas') ? 400 : 503;
      res.status(status).json({ error: formatted });
    }
  });

  // --- Global Speech Engine (ASR Transcription, Text Translation & WAV TTS) ---
  app.post('/api/v1/recognition/speech', async (req, res) => {
    try {
      const audioBase64 = String(req.body?.audio_base64 || '');
      const mimeType = String(req.body?.mime_type || 'audio/webm');
      const languageHint = req.body?.language ? String(req.body.language) : undefined;

      if (!audioBase64) {
        return res.status(400).json({ error: 'No se recibió segmento de audio para transcribir.' });
      }

      const result = await transcribeSpeechAudio({ audioBase64, mimeType, languageHint });
      res.json(result);
    } catch (error: unknown) {
      res.status(503).json({ error: formatGeminiError(error) });
    }
  });

  app.post('/api/v1/translation/text', async (req, res) => {
    try {
      const text = String(req.body?.text || '').trim();
      const sourceLanguage = String(req.body?.source_language || 'es-CO');
      const targetLanguage = String(req.body?.target_language || 'en-US');

      if (!text) {
        return res.status(400).json({ error: 'Ingrese texto para traducir.' });
      }

      const result = await translateSpokenText({ text, sourceLanguage, targetLanguage });
      res.json(result);
    } catch (error: unknown) {
      res.status(503).json({ error: formatGeminiError(error) });
    }
  });

  app.post('/api/v1/speech/synthesize', async (req, res) => {
    try {
      const text = String(req.body?.text || '').trim();
      const languageCode = String(req.body?.language || 'es-CO');
      if (!text) {
        return res.status(400).json({ error: 'Ingrese texto para sintetizar voz.' });
      }
      const audio = await synthesizeSpokenAudio({ text: text.slice(0, 600), languageCode });
      res.json(audio);
    } catch (error: unknown) {
      res.status(503).json({ error: formatGeminiError(error) });
    }
  });

  // --- AI Linguistic Tutor & Grammatical Breakdown ---
  app.post('/api/v1/ai/explain', async (req, res) => {
    try {
      const gloss = req.body?.gloss ? String(req.body.gloss).trim() : undefined;
      const spokenText = req.body?.spoken_text ? String(req.body.spoken_text).trim() : undefined;
      const glossSequence = Array.isArray(req.body?.gloss_sequence)
        ? req.body.gloss_sequence.map((g: unknown) => String(g).trim()).filter(Boolean)
        : undefined;
      const description = req.body?.description ? String(req.body.description).trim() : null;
      const signDescription = req.body?.sign_description
        ? String(req.body.sign_description).trim()
        : null;
      const signLanguage = req.body?.sign_language ? String(req.body.sign_language).trim() : 'LSC';

      if (!gloss && !spokenText && (!glossSequence || glossSequence.length === 0)) {
        return res
          .status(400)
          .json({ error: 'Indique una glosa, secuencia o frase para generar la explicación lingüística.' });
      }

      const explanation = await explainSignOrPhraseWithAi({
        gloss,
        spokenText,
        glossSequence,
        description,
        signDescription,
        signLanguage,
      });
      res.json(explanation);
    } catch (error: unknown) {
      res.status(503).json({ error: formatGeminiError(error) });
    }
  });

  // --- Consent-Gated Conversation History ---
  app.get('/api/v1/conversations', requireAuth, async (req: AuthRequest, res) => {
    try {
      const items = await listUserConversations(req.user!.uid);
      res.json({ conversations: items });
    } catch (error: unknown) {
      const msg = error instanceof Error ? error.message : 'Error al consultar historial.';
      res.status(500).json({ error: msg });
    }
  });

  app.delete('/api/v1/conversations/:id', requireAuth, async (req: AuthRequest, res) => {
    try {
      const ok = await deleteUserConversation(req.user!.uid, req.params.id);
      res.json({ deleted: ok });
    } catch (error: unknown) {
      const msg = error instanceof Error ? error.message : 'Error al eliminar conversación.';
      res.status(500).json({ error: msg });
    }
  });

  app.delete('/api/v1/conversations', requireAuth, async (req: AuthRequest, res) => {
    try {
      const purgedCount = await deleteAllUserHistory(req.user!.uid);
      res.json({ purgedCount });
    } catch (error: unknown) {
      const msg = error instanceof Error ? error.message : 'Error al purgar historial.';
      res.status(500).json({ error: msg });
    }
  });

  // --- Linguistic Contributor Portal & Governance ---
  app.get('/api/v1/contributions', async (req, res) => {
    try {
      const status = typeof req.query.status === 'string' ? req.query.status : undefined;
      const items = await listLinguisticContributions(status);
      res.json({ contributions: items });
    } catch (error: unknown) {
      const msg = error instanceof Error ? error.message : 'Error al consultar aportes.';
      res.status(500).json({ error: msg });
    }
  });

  app.post('/api/v1/contributions', requireAuth, async (req: AuthRequest, res) => {
    try {
      const uid = req.user!.uid;
      await getOrCreateUser(
        uid,
        req.user!.email || `${uid}@globalsign.local`,
        req.user!.name || null
      );
      const created = await submitLinguisticContribution({
        contributorUid: uid,
        signEntryId: req.body?.signEntryId || null,
        languageCode: String(req.body?.languageCode || 'LSC'),
        proposedGloss: String(req.body?.proposedGloss || ''),
        contributionType: String(req.body?.contributionType || 'kinematic_annotation'),
        regionVariant: req.body?.regionVariant ? String(req.body.regionVariant) : undefined,
        handshape: req.body?.handshape ? String(req.body.handshape) : undefined,
        orientation: req.body?.orientation ? String(req.body.orientation) : undefined,
        location: req.body?.location ? String(req.body.location) : undefined,
        movement: req.body?.movement ? String(req.body.movement) : undefined,
        nonManualFeatures: req.body?.nonManualFeatures
          ? String(req.body.nonManualFeatures)
          : undefined,
        exampleGloss: req.body?.exampleGloss ? String(req.body.exampleGloss) : undefined,
        notes: req.body?.notes ? String(req.body.notes) : undefined,
        consentConfirmed: Boolean(req.body?.consentConfirmed),
      });
      res.status(201).json({ contribution: created });
    } catch (error: unknown) {
      const msg = error instanceof Error ? error.message : 'Error al enviar aporte lingüístico.';
      res.status(400).json({ error: msg });
    }
  });

  app.patch('/api/v1/contributions/:id/review', requireAuth, async (req: AuthRequest, res) => {
    try {
      const uid = req.user!.uid;
      const profile = await getOrCreateUser(
        uid,
        req.user!.email || `${uid}@globalsign.local`,
        req.user!.name || null
      );
      if (profile.role !== 'admin' && profile.role !== 'validator' && profile.role !== 'linguist') {
        return res
          .status(403)
          .json({ error: 'Se requiere rol de validador o comité lingüístico para aprobar cambios.' });
      }
      const updated = await reviewLinguisticContribution({
        reviewerUid: uid,
        contributionId: req.params.id,
        editorialStatus: req.body?.editorialStatus,
        reviewerNotes: req.body?.reviewerNotes,
      });
      res.json({ contribution: updated });
    } catch (error: unknown) {
      const msg = error instanceof Error ? error.message : 'Error al revisar el aporte.';
      res.status(500).json({ error: msg });
    }
  });

  // --- Frontend Serving (Vite Dev Middleware or Production Static Dist) ---
  if (process.env.NODE_ENV !== 'production') {
    const hmrDisabled = process.env.DISABLE_HMR === 'true';
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        hmr: hmrDisabled ? false : { server },
      },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  server.listen(PORT, '0.0.0.0', () => {
    console.log(`Global Sign AI server listening on http://0.0.0.0:${PORT}`);
    void ensureLscLexiconLoaded().catch(() => {});
  });
}

startServer();
