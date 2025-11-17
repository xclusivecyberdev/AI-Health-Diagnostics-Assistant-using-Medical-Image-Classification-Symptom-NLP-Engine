import React from 'react'
import { Routes, Route } from 'react-router-dom'
import { Container, Box, Alert } from '@mui/material'
import Header from './components/Header'
import HomePage from './pages/HomePage'
import ImageAnalysisPage from './pages/ImageAnalysisPage'
import SymptomAnalysisPage from './pages/SymptomAnalysisPage'
import CombinedAnalysisPage from './pages/CombinedAnalysisPage'
import ResultsPage from './pages/ResultsPage'

const App: React.FC = () => {
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', minHeight: '100vh' }}>
      <Header />

      {/* Medical Disclaimer */}
      <Alert
        severity="warning"
        sx={{
          borderRadius: 0,
          fontWeight: 'bold',
          textAlign: 'center'
        }}
      >
        ⚠️ MEDICAL DISCLAIMER: This is NOT a medical diagnosis tool.
        Always consult qualified healthcare professionals for medical advice.
      </Alert>

      <Container maxWidth="lg" sx={{ mt: 4, mb: 4, flex: 1 }}>
        <Routes>
          <Route path="/" element={<HomePage />} />
          <Route path="/image-analysis" element={<ImageAnalysisPage />} />
          <Route path="/symptom-analysis" element={<SymptomAnalysisPage />} />
          <Route path="/combined-analysis" element={<CombinedAnalysisPage />} />
          <Route path="/results/:analysisId" element={<ResultsPage />} />
        </Routes>
      </Container>

      <Box
        component="footer"
        sx={{
          py: 3,
          px: 2,
          mt: 'auto',
          backgroundColor: (theme) =>
            theme.palette.mode === 'light'
              ? theme.palette.grey[200]
              : theme.palette.grey[800],
          textAlign: 'center'
        }}
      >
        <small>
          AI Health Diagnostics Assistant v1.0.0 | For Educational Purposes Only
        </small>
      </Box>
    </Box>
  )
}

export default App
